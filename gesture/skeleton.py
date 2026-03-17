import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


def build_openpose_adjacency(num_joints: int = 17) -> torch.Tensor:
    edges = [
        (0, 1), (0, 2), (1, 3), (2, 4),
        (0, 5), (0, 6), (5, 7), (7, 9),
        (6, 8), (8, 10), (5, 6), (5, 11),
        (6, 12), (11, 12), (11, 13), (13, 15),
        (12, 14), (14, 16),
    ]
    A = torch.eye(num_joints)
    for i, j in edges:
        if i < num_joints and j < num_joints:
            A[i, j] = 1.0
            A[j, i] = 1.0
    D = A.sum(dim=1)
    D_inv_sqrt = torch.diag(torch.pow(D + 1e-6, -0.5))
    return D_inv_sqrt @ A @ D_inv_sqrt


class SpatialGraphConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.attn = nn.Sequential(
            nn.Conv2d(out_channels, max(1, out_channels // 4), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, out_channels // 4), 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = torch.einsum("nctv,vw->nctw", x, A)
        return x * self.attn(x)


class STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.sgc = SpatialGraphConv(in_channels, out_channels)
        self.tcn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=(9, 1), stride=(stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(0.2),
        )
        if in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        x = self.sgc(x, A)
        x = self.tcn(x)
        return self.relu(x + res)


class SSTGCN(nn.Module):
    def __init__(self, num_classes: int, num_joints: int = 17, in_channels: int = 3):
        super().__init__()
        self.register_buffer("A", build_openpose_adjacency(num_joints))
        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)
        self.blocks = nn.ModuleList(
            [
                STGCNBlock(in_channels, 64, stride=1),
                STGCNBlock(64, 64, stride=1),
                STGCNBlock(64, 128, stride=2),
                STGCNBlock(128, 256, stride=2),
            ]
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, T, V]
        n, c, t, v = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(n, v * c, t)
        x = self.data_bn(x)
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        for block in self.blocks:
            x = block(x, self.A)
        return self.head(x)


class RealtimePoseEmotion:
    def __init__(
        self,
        model_path: str,
        class_names: List[str],
        seq_len: int,
        device: str,
        pose_model: str,
        det_model: str,
    ) -> None:
        self.seq_len = seq_len
        self.num_joints = 17
        self.class_names = class_names
        self.device = device
        self.buffer: deque[np.ndarray] = deque(maxlen=seq_len)
        self.last_probs: Optional[np.ndarray] = None

        ckpt = torch.load(model_path, map_location=device)
        if "num_classes" in ckpt:
            num_classes = int(ckpt["num_classes"])
        else:
            num_classes = len(class_names)
        self.model = SSTGCN(num_classes=num_classes, num_joints=self.num_joints).to(device)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        try:
            from mmpose.apis import MMPoseInferencer
        except ImportError as e:
            raise RuntimeError("MMPose is not installed. Please install mmpose/mmcv/mmengine.") from e

        self.inferencer = MMPoseInferencer(pose2d=pose_model, det_model=det_model)
        self.edges = [
            (0, 1), (0, 2), (1, 3), (2, 4),
            (0, 5), (0, 6), (5, 7), (7, 9),
            (6, 8), (8, 10), (5, 6), (5, 11),
            (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16),
        ]

    def _infer_pose(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        result_iter = self.inferencer(frame, show=False, return_vis=False)
        result = next(result_iter)
        preds = result.get("predictions", [])
        if len(preds) == 0:
            return np.zeros((self.num_joints, 2), dtype=np.float32), np.zeros((self.num_joints,), dtype=np.float32)

        persons = preds[0] if isinstance(preds[0], list) else preds
        if len(persons) == 0:
            return np.zeros((self.num_joints, 2), dtype=np.float32), np.zeros((self.num_joints,), dtype=np.float32)

        best = max(persons, key=lambda p: float(np.mean(p.get("keypoint_scores", [0.0]))))
        keypoints = np.array(best["keypoints"], dtype=np.float32)[: self.num_joints, :2]
        scores = np.array(best["keypoint_scores"], dtype=np.float32)[: self.num_joints]
        return keypoints, scores

    def _make_feature(self, keypoints: np.ndarray, scores: np.ndarray, w: int, h: int) -> np.ndarray:
        feat = np.zeros((self.num_joints, 3), dtype=np.float32)
        feat[:, 0] = keypoints[:, 0] / max(w, 1)
        feat[:, 1] = keypoints[:, 1] / max(h, 1)
        feat[:, 2] = scores
        return feat

    def _predict(self) -> Optional[np.ndarray]:
        if len(self.buffer) < self.seq_len:
            return None
        seq = np.stack(list(self.buffer), axis=0)  # [T, V, C]
        x = np.transpose(seq, (2, 0, 1))  # [C, T, V]
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(self.device)
            logits = self.model(xt)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        self.last_probs = probs
        return probs

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        h, w = frame.shape[:2]
        keypoints, scores = self._infer_pose(frame)
        feat = self._make_feature(keypoints, scores, w, h)
        self.buffer.append(feat)
        probs = self._predict()
        return keypoints, scores, probs

    def draw(self, frame: np.ndarray, keypoints: np.ndarray, scores: np.ndarray, probs: Optional[np.ndarray], fps: float) -> None:
        for i, j in self.edges:
            if scores[i] > 0.2 and scores[j] > 0.2:
                p1 = (int(keypoints[i, 0]), int(keypoints[i, 1]))
                p2 = (int(keypoints[j, 0]), int(keypoints[j, 1]))
                cv2.line(frame, p1, p2, (255, 180, 0), 2)
        for i in range(len(keypoints)):
            if scores[i] > 0.2:
                p = (int(keypoints[i, 0]), int(keypoints[i, 1]))
                cv2.circle(frame, p, 3, (0, 255, 0), -1)

        current_probs = probs if probs is not None else self.last_probs
        if current_probs is not None and len(self.class_names) >= len(current_probs):
            pred_idx = int(np.argmax(current_probs))
            pred_name = self.class_names[pred_idx]
            pred_score = float(current_probs[pred_idx])
            cv2.putText(frame, f"Emotion: {pred_name}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 240, 30), 2)
            cv2.putText(frame, f"Score: {pred_score:.2f}", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 240, 30), 2)
        else:
            cv2.putText(frame, "Emotion: warming up...", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 240, 30), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (12, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 240, 30), 2)


def run_realtime(args: argparse.Namespace) -> None:
    engine = RealtimePoseEmotion(
        model_path=args.model_path,
        class_names=json.loads(args.class_names),
        seq_len=args.seq_len,
        device=args.device,
        pose_model=args.pose_model,
        det_model=args.det_model,
    )

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: {args.camera_id}")

    frame_count = 0
    t0 = time.time()
    fps = 0.0
    print("Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1
        keypoints, scores, probs = engine.process_frame(frame)
        dt = time.time() - t0
        if dt > 0:
            fps = frame_count / dt
        engine.draw(frame, keypoints, scores, probs, fps)
        cv2.imshow("MMPose + S-STGCN Realtime Emotion", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Realtime pose emotion recognition with MMPose + S-STGCN")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained S-STGCN checkpoint (.pt)")
    parser.add_argument(
        "--class-names",
        type=str,
        default='["happy","sad","angry","neutral"]',
        help='JSON list, e.g. ["happy","sad","angry","neutral"]',
    )
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pose-model", type=str, default="rtmpose-m_8xb256-420e_coco-256x192")
    parser.add_argument("--det-model", type=str, default="rtmdet_m_8xb32-300e_coco")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    run_realtime(args)


if __name__ == "__main__":
    main()
