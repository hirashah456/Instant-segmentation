"""
run_segmentation.py
-------------------
Standalone instance segmentation inference script.

Usage:
    python scripts/run_segmentation.py --model maskrcnn --images ./data/oxford-iiit-pet/images --num 5
    python scripts/run_segmentation.py --model detectron2 --images ./data/oxford-iiit-pet/images --num 5
"""

import argparse
import os
import torch
import matplotlib.pyplot as plt


def run_maskrcnn(img_folder: str, num_images: int):
    import torchvision
    from torchvision.transforms import functional as F
    from PIL import Image

    print("[Mask R-CNN] Loading pretrained model...")
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"[Mask R-CNN] Running on: {device}")

    img_files = [f for f in os.listdir(img_folder) if f.endswith(".jpg")][:num_images]

    for img_file in img_files:
        img_path = os.path.join(img_folder, img_file)
        img = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(img).to(device)

        with torch.no_grad():
            prediction = model([img_tensor])[0]

        masks = prediction["masks"] > 0.5
        scores = prediction["scores"]

        plt.figure(figsize=(10, 10))
        plt.imshow(img)
        for j in range(len(masks)):
            if scores[j] > 0.5:
                mask = masks[j, 0].cpu()
                plt.imshow(mask, alpha=0.5)

        plt.title(f"Mask R-CNN — {img_file}")
        plt.axis("off")
        out_path = os.path.join("outputs", f"maskrcnn_{img_file}")
        os.makedirs("outputs", exist_ok=True)
        plt.savefig(out_path, bbox_inches="tight")
        print(f"  Saved: {out_path}")
        plt.close()


def run_detectron2(img_folder: str, num_images: int):
    import cv2
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    from detectron2.utils.visualizer import Visualizer
    from detectron2.data import MetadataCatalog
    from detectron2 import model_zoo

    print("[Detectron2] Setting up config...")
    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    )
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Detectron2] Running on: {cfg.MODEL.DEVICE}")

    predictor = DefaultPredictor(cfg)

    img_files = [f for f in os.listdir(img_folder) if f.endswith(".jpg")][:num_images]
    os.makedirs("outputs", exist_ok=True)

    for img_file in img_files:
        img_path = os.path.join(img_folder, img_file)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        outputs = predictor(img)
        v = Visualizer(img_rgb, MetadataCatalog.get(cfg.DATASETS.TRAIN[0]), scale=1.0)
        out = v.draw_instance_predictions(outputs["instances"].to("cpu"))

        plt.figure(figsize=(10, 10))
        plt.imshow(out.get_image())
        plt.title(f"Detectron2 — {img_file}")
        plt.axis("off")
        out_path = os.path.join("outputs", f"detectron2_{img_file}")
        plt.savefig(out_path, bbox_inches="tight")
        print(f"  Saved: {out_path}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Instance Segmentation Inference")
    parser.add_argument(
        "--model",
        choices=["maskrcnn", "detectron2"],
        default="maskrcnn",
        help="Which model to use",
    )
    parser.add_argument(
        "--images",
        type=str,
        default="./data/oxford-iiit-pet/images",
        help="Path to image folder",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=5,
        help="Number of images to process",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.images):
        raise FileNotFoundError(f"Image folder not found: {args.images}")

    if args.model == "maskrcnn":
        run_maskrcnn(args.images, args.num)
    elif args.model == "detectron2":
        run_detectron2(args.images, args.num)


if __name__ == "__main__":
    main()
