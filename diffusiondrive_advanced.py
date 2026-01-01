from config import DATA_MODE
from data import load_map, load_nuscenes
from eval import render_examples, render_examples_nuscenes
from train import train_model


def main():
    if DATA_MODE == "nuscenes":
        print("Loading NuScenes dataset...")
        nusc = load_nuscenes()
        model = train_model(nusc=nusc)
        render_examples_nuscenes(nusc, model)
    else:
        print("Loading NuScenes map...")
        nusc_map, lane_tokens = load_map()
        model = train_model(nusc_map, lane_tokens)
        render_examples(nusc_map, lane_tokens, model)


if __name__ == "__main__":
    main()
