from celeste_rl.tasks import CONTROL_TASKS, Checkpoint, Task, forsaken_manifest, task_set


def test_forsaken_room_manifest_has_all_main_route_edges() -> None:
    manifest = forsaken_manifest()
    tasks = manifest.room_tasks()
    assert len(manifest.main_route) == 20
    assert len(tasks) == 19
    assert tasks[0].route == ("lvl_1", "lvl_2")
    assert tasks[-1].route == ("lvl_12a", "lvl_end")
    assert all(task.max_episode_steps == 400 for task in tasks)
    assert task_set("forsaken-rooms") == tasks


def test_segment_and_chapter_routes_cover_main_route() -> None:
    manifest = forsaken_manifest()
    segments = manifest.segment_tasks()
    assert [task.route[0] for task in segments] == ["lvl_1", "lvl_6", "lvl_9b"]
    assert [task.route[-1] for task in segments] == ["lvl_6", "lvl_9b", "lvl_end"]
    assert manifest.chapter_task().route == manifest.main_route


def test_control_curriculum_precedes_forsaken_rooms() -> None:
    tasks = task_set("control-to-forsaken")
    assert tasks[:3] == CONTROL_TASKS
    assert [task.id for task in tasks[:3]] == ["jump-benchmark", "dash-gap", "wall-grab"]
    assert tasks[3:] == forsaken_manifest().room_tasks()


def test_individual_control_task_sets() -> None:
    assert [task.id for task in task_set("dash")] == ["dash-gap"]
    assert [task.id for task in task_set("grab")] == ["wall-grab"]


def test_only_second_forsaken_room_has_reviewed_checkpoints() -> None:
    tasks = forsaken_manifest().room_tasks()
    assert not tasks[0].checkpoints
    assert [(checkpoint.x, checkpoint.y) for checkpoint in tasks[1].checkpoints] == [
        (344, -24), (392, -72), (472, -72), (512, -152)
    ]
    assert not tasks[2].checkpoints
    wire = tasks[1].to_wire()
    assert "checkpoints" not in wire and "checkpoint_reward" not in wire


def test_checkpoint_validation_and_containment() -> None:
    checkpoint = Checkpoint(10, 20, 2, 3)
    assert checkpoint.contains(12, 23)
    assert not checkpoint.contains(13, 23)
