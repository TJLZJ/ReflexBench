"""Paired single-env evaluation using independent H, E and d.

The simulator pauses during the blocking HTTP computation, then advances by
the declared delay with the appropriate old/hold actions. This implements a
controlled asynchronous timeline, independent of render speed and GPU speed.
Actual model/transport wall latency is logged separately. Legacy real-latency
evaluation remains available in eval.py and is not mixed with these results.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from task_profiles import check_success,resolve_profile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pi05"))
from schedule import ChunkSchedule, executed_targets
from initial_state import initial_state


def run_controlled(ev):
    info = ev.client.get_info()
    if resolve_profile(info['task']) != ev.task_profile or info['action_horizon'] != ev.action_horizon:
        raise ValueError('Policy task/horizon does not match the evaluator')
    if not info.get('checkpoint_id'):
        raise ValueError('Controlled evaluation requires an identified checkpoint')
    ev.policy_identity={k:info[k] for k in ('checkpoint_id','training_step','checkpoint','run_id','task','action_horizon')}
    ev.task_description = info["prompt"]
    schedule = ChunkSchedule(ev.action_horizon,ev.replan_steps,ev.delay_steps,ev.inference_mode)
    if abs(ev.ctrl_freq-25)>1e-6:
        raise ValueError("The approved protocol is 25 Hz")
    output = Path(ev.output_path)
    output.parent.mkdir(parents=True,exist_ok=True)
    trace = output.with_suffix(".trace.jsonl").open("w",buffering=1)
    states = output.with_suffix(".initial_states.jsonl").open("w",buffering=1)
    request_id = 0
    try:
        while not ev._done_enough():
            episode_id = ev.seed+len(ev.results)
            # Re-seed every episode, so differing termination lengths cannot change
            # the next episode's random initial state across methods.
            obs,_ = ev.env.reset(seed=episode_id)
            ev._apply_post_reset_task_overrides()
            obs = ev._refresh_obs_after_reset()
            ev._success_at_term[0] = False
            ev._hits_at_term[0] = None
            ev._clear_image_history([0]);ev._seed_image_history()
            schedule.reset()
            response = ev.client.session.post(ev.client.server_url+"/reset",json={"episode_id":episode_id},timeout=30)
            response.raise_for_status()
            state,state_hash = initial_state(ev.menv)
            states.write(json.dumps({"episode_id":episode_id,"sha256":state_hash,"state":state})+"\n")
            for writer in ev._video_writers.values():
                writer.start_episode(0)
            step,first_success,episode_done = 0,None,False
            episode_wall = time.perf_counter()
            while not episode_done:
                robot = ev.menv.scene["robot"]
                hold = np.concatenate([robot.data.joint_pos[0,ev.arm_ids].cpu().numpy(),
                    [float(robot.data.joint_pos[0,ev.finger_ids].mean() > ev.gripper_open_threshold)]])
                prefix,prefix_end = schedule.prefix(hold)
                frames = ev._capture_camera_images()
                payload = ev._build_obs(obs,frames)
                ev._commit_image_history(frames)
                payload.update(episode_id=episode_id,request_id=request_id,observation_step=step,
                    observation_time_s=step*ev.env_dt,inference_mode=ev.inference_mode,
                    delay_steps=ev.delay_steps,action_prefix=prefix.tolist(),prefix_end=prefix_end)
                begun = time.perf_counter()
                response = ev.client.session.post(ev.client.server_url+"/predict",json=payload,timeout=300)
                response.raise_for_status()
                result = response.json()
                if result.get("episode_id") != episode_id or result.get("request_id") != request_id:
                    raise ValueError("Stale policy response")
                chunk = np.asarray(result["actions"],dtype=np.float32)
                if chunk.shape != (1,ev.action_horizon,8):
                    raise ValueError(f"Unexpected chunk shape {chunk.shape}")
                trace.write(json.dumps({"event":"request","episode_id":episode_id,"request_id":request_id,
                    "observation_step":step,"ready_step":step+ev.delay_steps,"prefix_end":prefix_end,
                    "wall_latency_s":time.perf_counter()-begun,"server_latency_s":result.get("latency_s"),
                    "model_s":result.get("model_s"),"preprocess_s":result.get("preprocess_s"),
                    "raw_gripper_targets":chunk[0,:,7].tolist()})+"\n")
                actions = schedule.cycle(executed_targets(chunk[0]),hold)
                for source,absolute in actions:
                    action = ev._build_freeze_action() if absolute is None else ev._convert_abs_action_from(absolute[None,None],0)
                    ev._ep_actions[0].append(action[0].cpu().numpy())
                    ev._track_phase()
                    obs,rew,term,trunc,_ = ev.env.step(action)
                    step += 1
                    ev._record_control_step();ev._capture_frame()
                    # A terminal auto-reset has already cleared task fields, so use
                    # the existing pre-reset success snapshot in that case.
                    done = bool((term|trunc)[0].item())
                    success_now = ev._success_at_term[0] if done else check_success(ev.menv,ev.task_profile,0)
                    if first_success is None and success_now:
                        first_success = step
                    trace.write(json.dumps({"event":"action","episode_id":episode_id,"request_id":request_id,
                        "step":step,"source":source,"time_s":step*ev.env_dt,
                        "absolute_target":None if absolute is None else absolute.tolist(),
                        "env_action":action[0].cpu().tolist()})+"\n")
                    before = len(ev.results)
                    ev._process_dones(rew,term,trunc)
                    if len(ev.results)>before:
                        record = ev.results[-1]
                        assert record["length"] == step
                        record.update(episode_seed=episode_id,initial_state_sha256=state_hash,
                            first_success_length=first_success,
                            first_success_time_s=None if first_success is None else first_success*ev.env_dt,
                            physical_duration_s=step*ev.env_dt,wall_duration_s=time.perf_counter()-episode_wall,
                            valid_hits=ev._hits_at_term[0])
                        if record["success"] and first_success is None:
                            raise AssertionError("Official success without a recorded first-success step")
                        episode_done = True
                        schedule.reset()  # Never run remaining pre-reset actions.
                        break
                request_id += 1
    finally:
        trace.close();states.close()
