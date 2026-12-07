"""Render a learned rollout as a GIF, or play the grid manually."""
import argparse
from random import Random
from PIL import Image, ImageDraw
from environment import Gridworld, MAP
from robustness import CONDITIONS, EVAL_EPISODES, METHODS, RESULTS, SEEDS, evaluation_seed, read_policy


def frame(state, step, total, method):
    img = Image.new("RGB", (300, 342), "#f1f5f3")
    draw = ImageDraw.Draw(img)
    draw.text((15, 9), f"{method}    |    Step {step}    |    Reward {total}", fill="#182f38")
    for r, row in enumerate(MAP):
        for c, cell in enumerate(row):
            x, y = 15 + 54*c, 36 + 54*r
            color = {"#":"#40525a","S":"#d1e7ef","G":"#91d0ab"}.get(cell,"#ffffff")
            draw.rectangle((x,y,x+52,y+52), fill=color, outline="#bac9cb")
            if cell in "SG":
                draw.text((x+4,y+3),cell, fill="#173a40")
            if cell == "C" and not state[2]:
                draw.ellipse((x+17,y+17,x+35,y+35),fill="#eba62f")
            if state[:2] == (r,c):
                draw.ellipse((x+13,y+13,x+40,y+40),fill="#2355ae")
    draw.text((15,316),"Blue: agent   Gold: coin   G: goal", fill="#182f38")
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default=METHODS[0])
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--condition", choices=CONDITIONS, default="Original")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    parser.add_argument("--episode", type=int, default=1, help="Evaluation episode, 1 to 100")
    args = parser.parse_args()
    if not 1 <= args.episode <= EVAL_EPISODES:
        parser.error("--episode must be between 1 and 100")
    rng = Random(evaluation_seed(args.seed, args.episode))
    env = Gridworld(**CONDITIONS[args.condition], rng=rng)
    state, total = env.reset(), 0
    if not args.manual:
        policy = read_policy(args.method, args.seed)
    frames = [frame(state,0,0,args.method)] if not args.manual else []
    while not env.finished:
        if args.manual:
            for r,row in enumerate(MAP):
                print(" ".join("@" if (r,c)==state[:2] else "." if tile=="C" and state[2]
                               else tile for c,tile in enumerate(row)))
            key = input("Move [w/d/s/a] or q to quit: ").strip().lower()
            if key == "q":
                return
            if key not in ("w","d","s","a"):
                continue
            action = "wdsa".index(key)
        else:
            action = policy[state]
        state, reward, goal, _ = env.step(action)
        total += reward
        if not args.manual:
            frames.append(frame(state,env.steps,total,args.method))
    print(f"Goal={goal}, moves={env.steps}, reward={total}")
    if frames:
        name = args.method
        if args.condition != "Original" or args.seed != 0:
            name += f" - {args.condition} - seed {args.seed} ep {args.episode}"
        frames[0].save(RESULTS / (name + ".gif"), save_all=True,
                       append_images=frames[1:], duration=[450]*(len(frames)-1)+[1200], loop=0)


if __name__ == "__main__":
    main()
