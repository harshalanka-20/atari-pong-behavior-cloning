"""Use installed ALE Pong; no game assets or emulator are recreated here."""
import numpy as np

ENVIRONMENT_ID="ALE/Pong-v5"


def make_environment(render_mode=None):
    import gymnasium as gym
    import ale_py
    from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
    gym.register_envs(ale_py)
    # Match the original NoFrameskip-v4 configuration: no action stickiness,
    # base frame skip 1, then explicit AtariPreprocessing skip 4.
    env=gym.make(ENVIRONMENT_ID,obs_type="rgb",frameskip=1,repeat_action_probability=0.0,
                 full_action_space=False,render_mode=render_mode)
    try:
        env=AtariPreprocessing(env,noop_max=30,frame_skip=4,screen_size=84,
                    terminal_on_life_loss=False,grayscale_obs=True,grayscale_newaxis=False,scale_obs=False)
        env=FrameStackObservation(env,stack_size=4)
        if env.observation_space.shape != (4,84,84) or env.action_space.n!=6:
            raise RuntimeError("Environment shape or action count does not match the trained CNN.")
        return env
    except Exception:
        env.close()
        raise


def validate_observation(observation):
    x=np.asarray(observation)
    if x.shape != (4,84,84) or x.dtype!=np.uint8:
        raise ValueError(f"Expected four uint8 frames; got {x.shape} / {x.dtype}")
    return x
