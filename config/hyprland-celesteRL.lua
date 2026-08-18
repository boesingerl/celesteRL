-- Managed by celesteRL. Always place benchmark windows on their dedicated
-- workspace and laptop panel; the launcher applies the exact instance grid.
local celeste_monitor = "eDP-1"
hl.workspace_rule({ workspace = "name:celesteRL", monitor = celeste_monitor })
hl.window_rule({
    name = "celesteRL_benchmark_windows",
    match = { initial_title = "^celesteRL \\[[0-9]+\\]$" },
    float = true,
    monitor = celeste_monitor .. " silent",
    workspace = "name:celesteRL silent",
    opacity = "1.0 override 1.0 override",
    no_blur = true,
    no_initial_focus = true,
    rounding = 0,
    border_size = 1,
})
