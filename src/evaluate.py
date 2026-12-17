"""Evaluate trained behavior cloning and random actions on matched episode seeds."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import statistics
from .prepare_model import ROOT
from .environment import make_environment, validate_observation


def summarize(rows):
    if not rows:
        raise ValueError("At least one episode is required.")
    rewards=[float(r["reward"]) for r in rows]
    return {"episodes":len(rows),"mean_reward":statistics.mean(rewards),"reward_std":statistics.pstdev(rewards),
            "min_reward":min(rewards),"max_reward":max(rewards),
            "mean_steps":statistics.mean(int(r["steps"]) for r in rows),
            "terminated_episodes":sum(bool(r["terminated"]) for r in rows),
            "truncated_episodes":sum(bool(r["truncated"]) for r in rows),
            "positive_return_episodes":sum(r>0 for r in rewards)}


def run(agent,episodes,seed,max_steps,device,output,record=False,render=False,checkpoint=None):
    import torch
    from .model import load_policy
    policy=load_policy(device,checkpoint) if agent=="clone" else None
    render_mode="human" if render else ("rgb_array" if record else None)
    env=make_environment(render_mode)
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    try:
        for i in range(episodes):
            scenario=seed+i
            observation,_=env.reset(seed=scenario)
            env.action_space.seed(scenario)
            writer=None
            try:
                if record and i==0:
                    import imageio.v2 as imageio
                    writer=imageio.get_writer(str(output/"first_episode.mp4"),fps=15,macro_block_size=None)
                    writer.append_data(env.render())
                reward_sum=0.0
                terminated=truncated=False
                steps=0
                while not (terminated or truncated) and steps<max_steps:
                    obs=validate_observation(observation)
                    if policy is None:
                        action=int(env.action_space.sample())
                    else:
                        with torch.inference_mode():
                            logits=policy(torch.from_numpy(obs.copy()).unsqueeze(0).to(device))
                        action=int(logits.argmax(dim=1).item())
                    observation,reward,terminated,truncated,_=env.step(action)
                    steps+=1
                    reward_sum+=float(reward)
                    if writer is not None:
                        writer.append_data(env.render())
                if not (terminated or truncated) and steps>=max_steps:
                    truncated=True
                row={"episode":i+1,"seed":scenario,"reward":reward_sum,"steps":steps,
                     "terminated":bool(terminated),"truncated":bool(truncated)}
                rows.append(row)
                print(f"{agent} {i+1}/{episodes}: seed={scenario}, reward={reward_sum:+g}, steps={steps}, terminated={terminated}, truncated={truncated}",flush=True)
            finally:
                if writer is not None:
                    writer.close()
    finally:
        env.close()
    with (output/"episodes.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    result={"agent":agent,"seed":seed,"max_steps":max_steps,**summarize(rows)}
    (output/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent",choices=("clone","random","all"),default="all")
    p.add_argument("--episodes",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-steps",type=int,default=5000)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--record",action="store_true")
    p.add_argument("--render",action="store_true")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path,default=ROOT/"runtime"/"evaluation")
    a=p.parse_args()
    if a.episodes<1 or a.max_steps<1 or a.seed<0 or (a.record and a.render):
        p.error("Use positive episodes and max steps, nonnegative seed, and choose either --record or --render.")
    from .model import device_for
    device=device_for(a.device)
    print("Device:",device)
    agents=["random","clone"] if a.agent=="all" else [a.agent]
    result=[run(n,a.episodes,a.seed,a.max_steps,device,a.output/n,a.record,a.render,a.checkpoint) for n in agents]
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
