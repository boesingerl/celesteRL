using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading;
using Celeste;
using Microsoft.Xna.Framework;
using Microsoft.Xna.Framework.Graphics;
using Microsoft.Xna.Framework.Input;
using Monocle;
using Mono.Cecil.Cil;
using MonoMod.Cil;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace Celeste.Mod.RL;

public sealed class RLModule : EverestModule {
    private const int ProtocolVersion = 2;
    private const int ActionRepeat = 4;
    private const int ObservationWorldSize = 256;
    private const int ObservationSourceSize = 180;
    private const int ResetTimeoutFrames = 900;
    private const string BenchmarkSid = "boesingerl/celesteRL/Benchmark";
    private static readonly FieldInfo ContentLoadedField = typeof(Everest).GetField(
        "_ContentLoaded", BindingFlags.Static | BindingFlags.NonPublic);
    private static readonly FieldInfo GameActiveField = typeof(Game).GetField(
        "INTERNAL_isActive", BindingFlags.Instance | BindingFlags.NonPublic);

    private sealed class ControlAction {
        public int MoveX;
        public int MoveY;
        public bool Jump;
        public bool Dash;
        public bool Grab;
        public bool IsNeutral => MoveX == 0 && MoveY == 0 && !Jump && !Dash && !Grab;
    }

    private sealed class TaskSpec {
        public string Id;
        public string AreaSid;
        public List<string> Route;
        public string EntryRoom;
    }

    private sealed class BridgeRequest : IDisposable {
        public int RequestId;
        public string Command;
        public ControlAction Action;
        public TaskSpec Task;
        public JObject Metadata;
        public byte[] Image;
        public readonly ManualResetEventSlim Completed = new(false);
        public void Dispose() => Completed.Dispose();
    }

    public static RLModule Instance { get; private set; }
    public static RLSettings Settings => (RLSettings) Instance._Settings;
    public override Type SettingsType => typeof(RLSettings);

    private readonly ConcurrentQueue<BridgeRequest> requests = new();
    private readonly ManualResetEventSlim serverStarted = new(false);
    private Thread serverThread;
    private volatile bool stopping;
    private volatile bool releaseRequested;
    private Exception serverStartupError;
    private TimeSpan previousInactiveSleepTime;
    private int bridgePort;
    private int instanceId;

    // Celeste-thread-only state.
    private BridgeRequest activeRequest;
    private TaskSpec activeTask;
    private ControlAction currentAction = new();
    private bool resetting;
    private bool resetSceneStarted;
    private bool settlingTransition;
    private bool awaitingCapture;
    private bool taskActive;
    private bool died;
    private bool succeeded;
    private bool offRoute;
    private bool episodeDone;
    private int routeIndex;
    private int episodeId;
    private int decisionStep;
    private int gameFrame;
    private int resetFrames;
    private int framesThisDecision;
    private int settleFrames;
    private float segmentStartDistance;
    private float furthestRouteProgress;
    private Vector2 observationCenter;
    private Vector2 observationSpeed;
    private GrabModes previousGrabMode;
    private bool grabModeOverridden;

    public RLModule() => Instance = this;

    public override void Load() {
        bridgePort = ReadEnvironmentInt("CELESTE_RL_PORT", Settings.Port, 1, 65535);
        instanceId = ReadEnvironmentInt("CELESTE_RL_INSTANCE", 0, 0, 9999);
        Engine.Instance.Window.Title = $"celesteRL [{instanceId}]";
        previousInactiveSleepTime = Engine.Instance.InactiveSleepTime;
        Engine.Instance.InactiveSleepTime = TimeSpan.Zero;
        stopping = false;
        serverThread = new Thread(ServerLoop) { IsBackground = true, Name = "celesteRL bridge" };
        serverThread.Start();
        if (!serverStarted.Wait(TimeSpan.FromSeconds(5)))
            throw new InvalidOperationException("celesteRL bridge did not start within five seconds");
        if (serverStartupError != null)
            throw new InvalidOperationException($"celesteRL instance {instanceId} could not bind tcp://*:{bridgePort}", serverStartupError);

        On.Monocle.Engine.Update += EngineUpdate;
        On.Monocle.MInput.GamePadData.Update += GamePadUpdate;
        IL.Monocle.MInput.Update += MInputUpdate;
        On.Celeste.Level.Render += LevelRender;
        On.Celeste.Level.AfterRender += LevelAfterRender;
        Everest.Events.Player.OnDie += PlayerDied;
        Everest.Events.Level.OnTransitionTo += TransitionTo;
        SimplifiedGraphicsFeature.Initialize();
    }

    public override void Unload() {
        ReleaseControls();
        RestoreGrabMode();
        if (Engine.Instance != null)
            Engine.Instance.InactiveSleepTime = previousInactiveSleepTime;
        On.Monocle.Engine.Update -= EngineUpdate;
        On.Monocle.MInput.GamePadData.Update -= GamePadUpdate;
        IL.Monocle.MInput.Update -= MInputUpdate;
        On.Celeste.Level.Render -= LevelRender;
        On.Celeste.Level.AfterRender -= LevelAfterRender;
        Everest.Events.Player.OnDie -= PlayerDied;
        Everest.Events.Level.OnTransitionTo -= TransitionTo;
        SimplifiedGraphicsFeature.Unload();
        stopping = true;
        activeRequest?.Completed.Set();
        while (requests.TryDequeue(out BridgeRequest request)) {
            request.Metadata = Error(request.RequestId, "shutdown", "bridge is shutting down");
            request.Completed.Set();
        }
        if (serverThread != null && !serverThread.Join(TimeSpan.FromSeconds(2)))
            Logger.Log(LogLevel.Warn, "celesteRL", "bridge thread did not stop within two seconds");
        serverStarted.Dispose();
    }

    private void ServerLoop() {
        try {
            using ResponseSocket socket = new();
            socket.Bind($"tcp://*:{bridgePort}");
            Logger.Log(LogLevel.Info, "celesteRL", $"instance {instanceId} bridge listening on tcp://*:{bridgePort}");
            serverStarted.Set();
            while (!stopping) {
                if (!socket.TryReceiveFrameString(TimeSpan.FromMilliseconds(100), out string frame))
                    continue;
                BridgeRequest request = ParseRequest(frame, out JObject immediateError);
                if (request == null) {
                    releaseRequested = true;
                    socket.SendFrame(immediateError.ToString(Formatting.None));
                    continue;
                }
                requests.Enqueue(request);
                while (!stopping && !request.Completed.Wait(100)) { }
                request.Metadata ??= Error(request.RequestId, "shutdown", "bridge stopped before completing the request");
                string metadata = request.Metadata.ToString(Formatting.None);
                if (request.Image == null) socket.SendFrame(metadata);
                else socket.SendMoreFrame(metadata).SendFrame(request.Image);
                request.Dispose();
            }
        } catch (Exception exception) {
            if (!serverStarted.IsSet) { serverStartupError = exception; serverStarted.Set(); }
            else if (!stopping) Logger.LogDetailed(exception, "celesteRL bridge failed");
        }
    }

    private static BridgeRequest ParseRequest(string frame, out JObject error) {
        error = null;
        JObject json;
        try { json = JObject.Parse(frame); }
        catch { error = Error(-1, "invalid_json", "request must be a JSON object"); return null; }
        int requestId = json.Value<int?>("request_id") ?? -1;
        if (json.Value<int?>("protocol_version") != ProtocolVersion) {
            error = Error(requestId, "invalid_version", $"protocol_version must be {ProtocolVersion}"); return null;
        }
        if (requestId < 0) { error = Error(requestId, "invalid_request_id", "request_id must be non-negative"); return null; }
        string command = json.Value<string>("command");
        if (command != "reset" && command != "step") {
            error = Error(requestId, "invalid_command", "command must be reset or step"); return null;
        }
        if (command == "step") {
            if (json["action"] is not JObject action ||
                !TryInt(action, "move_x", -1, 1, out int moveX) ||
                !TryInt(action, "move_y", -1, 1, out int moveY) ||
                action["jump"]?.Type != JTokenType.Boolean || action["dash"]?.Type != JTokenType.Boolean ||
                action["grab"]?.Type != JTokenType.Boolean) {
                error = Error(requestId, "invalid_action", "action must contain move_x/move_y in [-1,1] and boolean jump/dash/grab");
                return null;
            }
            return new BridgeRequest { RequestId = requestId, Command = command, Action = new ControlAction {
                MoveX = moveX, MoveY = moveY, Jump = action.Value<bool>("jump"),
                Dash = action.Value<bool>("dash"), Grab = action.Value<bool>("grab")
            }};
        }
        TaskSpec task = ParseTask(json["task"] as JObject, out string taskError);
        if (task == null) { error = Error(requestId, "invalid_task", taskError); return null; }
        return new BridgeRequest { RequestId = requestId, Command = command, Task = task };
    }

    private static bool TryInt(JObject value, string name, int min, int max, out int result) {
        result = value.Value<int?>(name) ?? int.MinValue;
        return result >= min && result <= max;
    }

    private static TaskSpec ParseTask(JObject json, out string error) {
        if (json == null) {
            error = null;
            return new TaskSpec { Id = "jump-benchmark", AreaSid = BenchmarkSid,
                Route = new List<string> { "jump_start", "jump_goal" } };
        }
        string id = json.Value<string>("id");
        string sid = json.Value<string>("area_sid");
        JArray routeJson = json["route"] as JArray;
        List<string> route = routeJson?.Values<string>().ToList();
        if (string.IsNullOrWhiteSpace(id) || string.IsNullOrWhiteSpace(sid) || route == null ||
            route.Count < 2 || route.Any(string.IsNullOrWhiteSpace)) {
            error = "task requires non-empty id, area_sid, and at least two route rooms"; return null;
        }
        error = null;
        return new TaskSpec { Id = id, AreaSid = sid, Route = route, EntryRoom = json.Value<string>("entry_room") };
    }

    private void EngineUpdate(On.Monocle.Engine.orig_Update orig, Engine self, GameTime time) {
        GameActiveField?.SetValue(self, true);
        if (releaseRequested) { releaseRequested = false; ReleaseControls(); RestoreGrabMode(); }
        if (activeRequest == null && requests.TryDequeue(out BridgeRequest next)) {
            activeRequest = next;
            if (next.Command == "reset") BeginReset(next.Task);
            else if (episodeDone) CompleteError("episode_done", "reset is required after a terminal step");
            else if (!TryGetTaskPlayer(out _, out _, true)) CompleteError("scene_unavailable", "task scene or playable player unavailable");
            else ExecuteStep(orig, self, time);
        }

        if (resetting) { UpdateReset(orig, self, time); return; }
        if (settlingTransition) { UpdateTransitionSettle(orig, self, time); return; }
        if (awaitingCapture) return;
        if (Engine.Scene is Level && taskActive) return;
        orig(self, time);
    }

    private void BeginReset(TaskSpec task) {
        ReleaseControls();
        RestoreGrabMode();
        activeTask = task;
        taskActive = false;
        resetting = true;
        resetSceneStarted = awaitingCapture = settlingTransition = false;
        resetFrames = 0;
    }

    private void UpdateReset(On.Monocle.Engine.orig_Update orig, Engine self, GameTime time) {
        orig(self, time);
        resetFrames++;
        if (!resetSceneStarted) {
            if (ContentLoadedField?.GetValue(null) is not true) return;
            AreaData area = AreaData.Areas == null ? null : AreaData.Get(activeTask.AreaSid);
            MapData map = area?.Mode?[(int)AreaMode.Normal]?.MapData;
            if (map == null) {
                if (resetFrames >= ResetTimeoutFrames) { resetting = false; CompleteError("scene_unavailable", $"area {activeTask.AreaSid} is unavailable"); }
                return;
            }
            if (!ValidateTask(map, activeTask, out string reason)) { resetting = false; CompleteError("invalid_task", reason); return; }
            area.IntroType = Player.IntroTypes.None;
            if (SaveData.Instance == null) SaveData.Start(new SaveData { DebugMode = true, DoNotSave = true }, -1);
            LevelData start = ResolveRoom(map, activeTask.Route[0]);
            Session session = new(new AreaKey(area.ID, AreaMode.Normal), null, new AreaStats(area.ID)) { Level = start.Name };
            session.RespawnPoint = SelectSpawn(map, start, activeTask.EntryRoom);
            Engine.Scene = new LevelLoader(session);
            resetSceneStarted = true;
            return;
        }
        if (TryGetTaskPlayer(out Level level, out Player player, true) &&
            level.Session.Level == ResolveRoom(level.Session.MapData, activeTask.Route[0])?.Name && player.OnGround()) {
            resetting = false;
            taskActive = true;
            routeIndex = 0;
            episodeId++;
            decisionStep = gameFrame = settleFrames = 0;
            died = succeeded = offRoute = episodeDone = false;
            observationCenter = player.Center;
            observationSpeed = player.Speed;
            player.Sprite.Play("idle", true, false);
            player.Sprite.SetAnimationFrame(0);
            ConfigureObservationCamera(level);
            segmentStartDistance = Math.Max(DistanceToNextRoom(level, observationCenter), 1f);
            furthestRouteProgress = 0f;
            OverrideGrabMode();
            ReleaseControls();
            awaitingCapture = true;
        } else if (resetFrames >= ResetTimeoutFrames) {
            resetting = false; CompleteError("reset_timeout", $"player was not playable after {ResetTimeoutFrames} frames");
        }
    }

    private static bool ValidateTask(MapData map, TaskSpec task, out string reason) {
        foreach (string room in task.Route) {
            if (ResolveRoom(map, room) == null) { reason = $"room {room} does not exist in {task.AreaSid}"; return false; }
        }
        if (task.EntryRoom != null && ResolveRoom(map, task.EntryRoom) == null) {
            reason = $"entry room {task.EntryRoom} does not exist in {task.AreaSid}"; return false;
        }
        reason = null; return true;
    }

    private static Vector2 SelectSpawn(MapData map, LevelData start, string entryRoom) {
        if (start.Spawns == null || start.Spawns.Count == 0) return new Vector2(start.Bounds.Left + 16, start.Bounds.Bottom - 16);
        if (entryRoom == null) return start.Spawns[0];
        LevelData entry = ResolveRoom(map, entryRoom);
        Vector2 target = entry == null ? new Vector2(start.Bounds.Left, start.Bounds.Center.Y) : new Vector2(
            MathHelper.Clamp(start.Bounds.Center.X, entry.Bounds.Left, entry.Bounds.Right),
            MathHelper.Clamp(start.Bounds.Center.Y, entry.Bounds.Top, entry.Bounds.Bottom));
        return start.Spawns.OrderBy(spawn => Vector2.DistanceSquared(spawn, target)).First();
    }

    private void ExecuteStep(On.Monocle.Engine.orig_Update orig, Engine self, GameTime time) {
        TryGetTaskPlayer(out Level level, out _, true);
        currentAction = activeRequest.Action;
        framesThisDecision = settleFrames = 0;
        died = succeeded = offRoute = false;
        for (int i = 0; i < ActionRepeat; i++) {
            orig(self, time);
            framesThisDecision++; gameFrame++;
            UpdateObservedPlayer();
            if (died || succeeded || offRoute || settlingTransition) break;
        }
        decisionStep++;
        ReleaseControls();
        episodeDone = died || succeeded || offRoute;
        if (Engine.Scene is Level captureLevel && !captureLevel.Transitioning)
            ConfigureObservationCamera(captureLevel);
        if (!settlingTransition) awaitingCapture = true;
    }

    private void UpdateTransitionSettle(On.Monocle.Engine.orig_Update orig, Engine self, GameTime time) {
        ReleaseControls();
        orig(self, time);
        settleFrames++; gameFrame++;
        UpdateObservedPlayer();
        if (died) { settlingTransition = false; episodeDone = true; awaitingCapture = true; return; }
        if (TryGetTaskPlayer(out Level level, out _, true) &&
            level.Session.Level == ResolveRoom(level.Session.MapData, activeTask.Route[routeIndex])?.Name) {
            ConfigureObservationCamera(level);
            segmentStartDistance = Math.Max(DistanceToNextRoom(level, observationCenter), 1f);
            settlingTransition = false;
            awaitingCapture = true;
        } else if (settleFrames >= ResetTimeoutFrames) {
            settlingTransition = false;
            CompleteError("transition_timeout", "next room did not become playable before timeout");
        }
    }

    private void UpdateObservedPlayer() {
        if (Engine.Scene is Level level && level.Tracker.GetEntity<Player>() is Player player) {
            observationCenter = player.Center; observationSpeed = player.Speed;
        }
    }

    private bool TryGetTaskPlayer(out Level level, out Player player, bool playable) {
        level = Engine.Scene as Level;
        player = level?.Tracker.GetEntity<Player>();
        if (level == null || level.Session?.Area.GetSID() != activeTask?.AreaSid || player == null || player.Dead) return false;
        if (!playable) return true;
        int state = player.StateMachine.State;
        return !level.Transitioning && !level.FrozenOrPaused && !level.InCutscene &&
               (state == Player.StNormal || state == Player.StClimb || state == Player.StDash);
    }

    private void ConfigureObservationCamera(Level level) {
        level.Camera.Position = observationCenter - new Vector2(160f, 90f);
        level.Zoom = level.ZoomTarget = (float)ObservationSourceSize / ObservationWorldSize;
        level.ZoomFocusPoint = new Vector2(160f, 90f);
        level.ScreenPadding = 0f;
    }

    private void LevelRender(On.Celeste.Level.orig_Render orig, Level level) {
        try { orig(level); }
        catch { taskActive = resetting = false; ReleaseControls(); RestoreGrabMode(); throw; }
    }

    private void LevelAfterRender(On.Celeste.Level.orig_AfterRender orig, Level level) {
        orig(level);
        if (!awaitingCapture || activeRequest == null) return;
        if (!IsTaskLevel(level)) { CompleteError("scene_unavailable", "task level disappeared before capture"); return; }
        UpdateObservedPlayer();
        byte[] image;
        try { image = CaptureCenteredRgb(level); }
        catch (Exception exception) { Logger.LogDetailed(exception, "celesteRL capture failed"); CompleteError("capture_failed", exception.Message); return; }

        float reward = 0f;
        string eventName = activeRequest.Command == "reset" ? "reset" : "running";
        if (activeRequest.Command == "step") {
            float routeProgress = RouteProgress(level);
            float newProgress = Math.Max(0f, routeProgress - furthestRouteProgress);
            furthestRouteProgress = Math.Max(furthestRouteProgress, routeProgress);
            reward = 5f * newProgress - 0.001f;
            if (succeeded) { reward += 2f; eventName = "success"; }
            else if (died) { reward -= 1f; eventName = "death"; }
            else if (offRoute) { reward -= 1f; eventName = "off_route"; }
            else if (settleFrames > 0) { eventName = "transition"; }
        }
        activeRequest.Image = image;
        activeRequest.Metadata = Success(activeRequest.RequestId, reward, episodeDone, eventName, level);
        awaitingCapture = false;
        BridgeRequest completed = activeRequest; activeRequest = null; completed.Completed.Set();
    }

    private float DistanceToNextRoom(Level level, Vector2 position) {
        if (activeTask == null || routeIndex + 1 >= activeTask.Route.Count) return 0f;
        LevelData goal = ResolveRoom(level.Session.MapData, activeTask.Route[routeIndex + 1]);
        if (goal == null) return 0f;
        float x = MathHelper.Clamp(position.X, goal.Bounds.Left, goal.Bounds.Right);
        float y = MathHelper.Clamp(position.Y, goal.Bounds.Top, goal.Bounds.Bottom);
        return Vector2.Distance(position, new Vector2(x, y));
    }

    private float RouteProgress(Level level) {
        int edges = Math.Max(activeTask.Route.Count - 1, 1);
        if (routeIndex >= edges) return 1f;
        float remaining = DistanceToNextRoom(level, observationCenter);
        float segmentProgress = MathHelper.Clamp(1f - remaining / Math.Max(segmentStartDistance, 1f), 0f, 1f);
        return (routeIndex + segmentProgress) / edges;
    }

    private byte[] CaptureCenteredRgb(Level level) {
        // Gameplay is the post-zoom 320x180 virtual target. Level.Target is
        // pre-zoom and therefore cannot contain a 256-world-pixel vertical view.
        RenderTarget2D target = GameplayBuffers.Gameplay.Target;
        Color[] source = new Color[target.Width * target.Height]; target.GetData(source);
        const int output = 64;
        Vector2 screenCenter = new(160f, 90f);
        float originX = screenCenter.X - ObservationSourceSize / 2f;
        float originY = screenCenter.Y - ObservationSourceSize / 2f;
        byte[] rgb = new byte[output * output * 3];
        for (int y = 0; y < output; y++) {
            float sy = originY + (y + 0.5f) * ObservationSourceSize / output - 0.5f;
            int y0 = (int)Math.Floor(sy), y1 = y0 + 1; float fy = sy - (float)Math.Floor(sy);
            for (int x = 0; x < output; x++) {
                float sx = originX + (x + 0.5f) * ObservationSourceSize / output - 0.5f;
                int x0 = (int)Math.Floor(sx), x1 = x0 + 1; float fx = sx - (float)Math.Floor(sx);
                Color a = Color.Lerp(Sample(source, target.Width, target.Height, x0, y0), Sample(source, target.Width, target.Height, x1, y0), fx);
                Color b = Color.Lerp(Sample(source, target.Width, target.Height, x0, y1), Sample(source, target.Width, target.Height, x1, y1), fx);
                Color color = Color.Lerp(a, b, fy); int offset = (y * output + x) * 3;
                rgb[offset] = color.R; rgb[offset + 1] = color.G; rgb[offset + 2] = color.B;
            }
        }
        return rgb;
    }

    private static Color Sample(Color[] pixels, int width, int height, int x, int y) =>
        x < 0 || x >= width || y < 0 || y >= height ? Color.Black : pixels[y * width + x];

    private JObject Success(int requestId, float reward, bool terminated, string eventName, Level level) {
        Player player = level.Tracker.GetEntity<Player>();
        return new JObject {
            ["ok"] = true, ["protocol_version"] = ProtocolVersion, ["request_id"] = requestId,
            ["instance_id"] = instanceId, ["bridge_port"] = bridgePort,
            ["episode_id"] = episodeId, ["decision_step"] = decisionStep, ["game_frame"] = gameFrame,
            ["action_repeat"] = activeRequest.Command == "reset" ? 0 : framesThisDecision,
            ["settle_frames"] = activeRequest.Command == "reset" ? 0 : settleFrames,
            ["reward"] = reward, ["terminated"] = terminated, ["event"] = eventName,
            ["task_id"] = activeTask.Id, ["route_index"] = routeIndex, ["route_length"] = activeTask.Route.Count,
            ["next_room"] = routeIndex + 1 < activeTask.Route.Count ? activeTask.Route[routeIndex + 1] : null,
            ["image"] = new JObject { ["width"] = 64, ["height"] = 64, ["channels"] = 3, ["dtype"] = "uint8" },
            ["action_space"] = ActionSpaceJson(),
            ["debug"] = new JObject {
                ["x"] = observationCenter.X, ["y"] = observationCenter.Y,
                ["vx"] = observationSpeed.X, ["vy"] = observationSpeed.Y,
                ["room"] = level.Session.Level, ["controllable"] = TryGetTaskPlayer(out _, out _, true),
                ["on_ground"] = player?.OnGround() ?? false, ["player_state"] = player?.StateMachine.State ?? -1,
                ["dashes"] = player?.Dashes ?? -1, ["stamina"] = player?.Stamina ?? -1,
                ["grab_mode"] = global::Celeste.Settings.Instance?.GrabMode.ToString() ?? "missing",
                ["observation_world_size"] = ObservationWorldSize, ["controls_released"] = currentAction.IsNeutral,
                ["route_progress"] = furthestRouteProgress
            }
        };
    }

    private static JToken ActionSpaceJson() => JToken.Parse("{\"type\":\"multidiscrete\",\"components\":[{\"name\":\"move_x\",\"values\":[-1,0,1]},{\"name\":\"move_y\",\"values\":[-1,0,1]},{\"name\":\"jump\",\"values\":[false,true]},{\"name\":\"dash\",\"values\":[false,true]},{\"name\":\"grab\",\"values\":[false,true]}]}");
    private static JObject Error(int requestId, string code, string message) => new() {
        ["ok"] = false, ["protocol_version"] = ProtocolVersion, ["request_id"] = requestId,
        ["error"] = new JObject { ["code"] = code, ["message"] = message }
    };

    private void CompleteError(string code, string message) {
        ReleaseControls(); RestoreGrabMode();
        resetting = awaitingCapture = settlingTransition = taskActive = false;
        BridgeRequest completed = activeRequest; activeRequest = null;
        if (completed == null) return;
        completed.Metadata = Error(completed.RequestId, code, message); completed.Completed.Set();
    }

    private void PlayerDied(Player player) {
        if (taskActive && activeRequest?.Command == "step") died = true;
        ReleaseControls();
    }

    private void TransitionTo(Level level, LevelData next, Vector2 direction) {
        if (!taskActive || activeRequest?.Command != "step") return;
        string expected = routeIndex + 1 < activeTask.Route.Count
            ? ResolveRoom(level.Session.MapData, activeTask.Route[routeIndex + 1])?.Name : null;
        if (next.Name != expected) { offRoute = true; ReleaseControls(); return; }
        routeIndex++;
        if (routeIndex == activeTask.Route.Count - 1) succeeded = true;
        else settlingTransition = true;
        ReleaseControls();
    }

    private void OverrideGrabMode() {
        if (global::Celeste.Settings.Instance == null || grabModeOverridden) return;
        previousGrabMode = global::Celeste.Settings.Instance.GrabMode;
        global::Celeste.Settings.Instance.GrabMode = GrabModes.Hold;
        grabModeOverridden = true;
    }

    // Vanilla binary map element names include "lvl_", while Everest's MapData
    // exposes runtime LevelData.Name values without it. Accept the manifest's
    // stable decoded names and resolve them against either representation.
    private static LevelData ResolveRoom(MapData map, string name) {
        if (map == null || name == null) return null;
        LevelData room = map.Get(name);
        if (room == null && name.StartsWith("lvl_", StringComparison.Ordinal)) room = map.Get(name.Substring(4));
        return room;
    }

    private void RestoreGrabMode() {
        if (!grabModeOverridden || global::Celeste.Settings.Instance == null) return;
        global::Celeste.Settings.Instance.GrabMode = previousGrabMode;
        grabModeOverridden = false;
    }

    private void ReleaseControls() {
        currentAction = new ControlAction();
        GamePadState released = new(new GamePadThumbSticks(Vector2.Zero, Vector2.Zero), new GamePadTriggers(0, 0),
            new GamePadButtons(0), new GamePadDPad(ButtonState.Released, ButtonState.Released, ButtonState.Released, ButtonState.Released));
        for (int i = 0; i < MInput.GamePads.Length; i++) {
            MInput.GamePads[i].PreviousState = released; MInput.GamePads[i].CurrentState = released;
        }
    }

    private bool IsTaskLevel(Level level) => level?.Session?.Area.GetSID() == activeTask?.AreaSid;
    private static int ReadEnvironmentInt(string name, int fallback, int minimum, int maximum) {
        string raw = Environment.GetEnvironmentVariable(name);
        if (string.IsNullOrWhiteSpace(raw)) return fallback;
        if (!int.TryParse(raw, out int value) || value < minimum || value > maximum)
            throw new InvalidOperationException($"{name} must be between {minimum} and {maximum}, got {raw}");
        return value;
    }

    private void GamePadUpdate(On.Monocle.MInput.GamePadData.orig_Update orig, MInput.GamePadData gamePad) {
        orig(gamePad);
        if (!taskActive || activeRequest?.Command != "step" || Engine.Scene is not Level level || !IsTaskLevel(level)) return;
        bool left = currentAction.MoveX < 0, right = currentAction.MoveX > 0;
        bool up = currentAction.MoveY < 0, down = currentAction.MoveY > 0;
        Buttons buttons = (left ? Buttons.DPadLeft : 0) | (right ? Buttons.DPadRight : 0) |
                          (up ? Buttons.DPadUp : 0) | (down ? Buttons.DPadDown : 0) |
                          (currentAction.Jump ? Buttons.A : 0) | (currentAction.Dash ? Buttons.X : 0) |
                          (currentAction.Grab ? Buttons.LeftShoulder : 0);
        GamePadState state = new(new GamePadThumbSticks(Vector2.Zero, Vector2.Zero),
            new GamePadTriggers(currentAction.Grab ? 1f : 0f, 0f),
            new GamePadButtons(buttons), new GamePadDPad(up ? ButtonState.Pressed : ButtonState.Released,
                down ? ButtonState.Pressed : ButtonState.Released, left ? ButtonState.Pressed : ButtonState.Released,
                right ? ButtonState.Pressed : ButtonState.Released));
        gamePad.PreviousState = gamePad.CurrentState; gamePad.CurrentState = state; MInput.ControllerHasFocus = true;
    }

    private static void MInputUpdate(ILContext il) {
        ILCursor cursor = new(il); cursor.Goto(il.Instrs.Count - 1);
        if (cursor.TryGotoPrev(MoveType.After, instruction => instruction.MatchCallvirt<MInput.MouseData>("UpdateNull")))
            cursor.EmitDelegate<Action>(UpdateGamePads);
        if (cursor.TryGotoNext(MoveType.After, instruction => instruction.MatchLdcI4(0)))
            cursor.Emit(OpCodes.Ldc_I4_4).Emit(OpCodes.Add);
    }

    private static void UpdateGamePads() {
        for (int i = 0; i < 4; i++) {
            if (MInput.Active) MInput.GamePads[i].Update(); else MInput.GamePads[i].UpdateNull();
        }
    }
}
