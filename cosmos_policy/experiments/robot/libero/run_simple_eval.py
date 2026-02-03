
import os
import draccus
import numpy as np
import torch
from pathlib import Path
from libero.libero.envs import OffScreenRenderEnv
from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig
from cosmos_policy.experiments.robot.robot_utils import (
    get_image_resize_size,
)
from cosmos_policy.utils.utils import set_seed_everywhere
from cosmos_policy.experiments.robot.cosmos_utils import (
    get_model,
    get_action,
    load_dataset_stats,
    init_t5_text_embeddings_cache,
    get_t5_embedding_from_cache,
)
from cosmos_policy.experiments.robot.libero.libero_utils import (
    save_rollout_video,
    save_rollout_video_with_future_image_predictions,
)

def run_simple_eval(cfg: PolicyEvalConfig):
    # Setup paths
    # Assuming custom_task.bddl is in the root of the repo
    repo_root = Path(__file__).parents[4] # Adjust based on depth
    bddl_path = os.path.abspath("simple_task.bddl")
    
    if not os.path.exists(bddl_path):
        print(f"Error: BDDL file not found at {bddl_path}")
        return

    print(f"Loading simple BDDL: {bddl_path}")

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize Environment FIRST to verify BDDL without GPU
    # Cosmos Policy expects 256x256
    env_args = {
        "bddl_file_name": bddl_path,
        "camera_heights": 256,
        "camera_widths": 256,
        "render_gpu_device_id": 0
    }
    
    # LIBERO env
    try:
        print("Initializing LIBERO environment...")
        env = OffScreenRenderEnv(**env_args)
        env.seed(cfg.seed)
        print("LIBERO environment initialized successfully.")
    except Exception as e:
        print(f"Failed to initialize environment: {e}")
        raise e
    
    # Load model
    print("Loading model (requires GPU)...")
    model, _ = get_model(cfg)
    model.eval()

    # Load stats and embeddings
    dataset_stats = load_dataset_stats(cfg.dataset_stats_path)
    # init_t5_text_embeddings_cache returns None (in-place global update), do not assign it!
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    
    # Task Description (Hardcoded matching the BDDL)
    task_description = "put both the alphabet soup and the tomato sauce in the basket"
    print(f"Task: {task_description}")

    # Reset
    obs = env.reset()
    
    # Resize size
    # resize_size = get_image_resize_size(cfg.config)
    # resize_size = get_image_resize_size(cfg.config)
    resize_size = 224 # Hardcoded to match COSMOS_IMAGE_SIZE
    
    # Ensure suite is set for get_action logic
    if not hasattr(cfg, "suite") or not cfg.suite:
        cfg.suite = "libero"

    # Rollout loop
    replay_images = []
    replay_wrist_images = []
    future_image_predictions_list = []
    
    done = False
    steps = 0
    max_steps = 300 # Safety limit
    
    # Action queue for temporal aggregation
    from collections import deque
    action_queue = deque(maxlen=cfg.num_open_loop_steps)
    
    print(f"Starting rollout with chunk_size={cfg.chunk_size}, open_loop={cfg.num_open_loop_steps}...")
    
    while not done and steps < max_steps:

        # Prepare observation
        # LIBERO images are often upside down, Cosmos expects them handled.
        # Check run_libero_eval.py: it calls get_libero_image which flips if cfg.flip_images is True
        
        # Extract images
        # Keys in OffScreenRenderEnv usually: 'agentview_image', 'robot0_eye_in_hand_image'
        primary_img = obs["agentview_image"]
        wrist_img = obs["robot0_eye_in_hand_image"]
        
        # Preprocess images (Flip if needed)
        # Standard LIBERO eval uses flip_images=True
        if cfg.flip_images:
            primary_img = np.flipud(primary_img)
            wrist_img = np.flipud(wrist_img)
            
        # Append to replay
        replay_images.append(primary_img)
        if cfg.use_wrist_image:
             replay_wrist_images.append(wrist_img)
        
        # Proprioception
        # gripper_states (2) + joint_states (7) + gripper_qpos (2) ??
        # run_libero_eval uses obs["robot0_eef_pos"], "robot0_eef_quat", "robot0_gripper_qpos"
        # and concatenates them.
        
        proprio = np.concatenate([
            obs["robot0_eef_pos"],
            obs["robot0_eef_quat"],
            obs["robot0_gripper_qpos"]
        ])
        
        # Prepare dict for model
        # The model wrappers handle the history/stacking.
        # We just need to pass the current frame.
        
        # Check if we need to requery
        if len(action_queue) == 0:
            # We need to construct the observation dict expected by the model.
            model_obs = {
                "primary_image": primary_img, # (H, W, 3)
                "proprio": proprio,
            }
            if cfg.use_wrist_image:
                model_obs["wrist_image"] = wrist_img

            # Get Text Embedding
            # Use helper function that handles cache lookup and computation
            
            # Get Action
            # get_action returns a dict with "actions" key which is a list of actions
            result = get_action(
                cfg=cfg,
                model=model,
                dataset_stats=dataset_stats,
                obs=model_obs,
                task_label_or_embedding=task_description, # Pass string, get_action computes embedding
            )
            actions = result["actions"]
            action_queue.extend(actions)
            
            # Capture future image predictions if available
            if "future_image_predictions" in result:
                future_image_predictions_list.append(result["future_image_predictions"])
            
        # Take action from queue
        action = action_queue.popleft()
        
        # Step Env
        obs, reward, done, info = env.step(action)
        steps += 1
        
        if steps % 10 == 0:
            print(f"Step {steps}, Reward: {reward}")
            
    print("Episode finished.")
    
    # Save video with future predictions
    future_primary_image_predictions = None
    if cfg.use_third_person_image and len(future_image_predictions_list) > 0:
         future_primary_image_predictions = [x["future_image"] for x in future_image_predictions_list]
         
    future_wrist_image_predictions = None
    if cfg.use_wrist_image and len(future_image_predictions_list) > 0:
        future_wrist_image_predictions = [x["future_wrist_image"] for x in future_image_predictions_list]

    # Save regular video
    save_rollout_video(
        replay_images,
        0, # episode_idx
        success=done,
        task_description=task_description,
    )
    
    save_rollout_video_with_future_image_predictions(
        replay_images,
        0, # episode_idx
        success=done,
        task_description=task_description,
        chunk_size=cfg.chunk_size,
        num_open_loop_steps=cfg.num_open_loop_steps,
        rollout_wrist_images=replay_wrist_images,
        future_primary_image_predictions=future_primary_image_predictions,
        future_wrist_image_predictions=future_wrist_image_predictions,
        show_diff=False,
    )

if __name__ == "__main__":
    print("DEBUG: Starting script...", flush=True)
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Load config manually
    try:
        cfg = draccus.parse(PolicyEvalConfig)
        print("DEBUG: Config parsed successfully.", flush=True)
        run_simple_eval(cfg)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"DEBUG: Error during execution: {e}", flush=True)
    
    print("DEBUG: Script finished.", flush=True)
