import os
import glob
import cv2
import numpy as np
from pathlib import Path
import mediapipe as mp

def normalize_keypoints(keypoints):
    # keypoints: np.ndarray of shape (66,)
    if np.all(keypoints == 0):
        return keypoints
    
    xs = keypoints[0::2]
    ys = keypoints[1::2]
    
    # Translate hips to (0, 0) if detected, otherwise translate mean to (0, 0)
    # Hips are landmark 23 (left hip) and 24 (right hip)
    if xs[23] != 0 and xs[24] != 0:
        origin_x = (xs[23] + xs[24]) / 2.0
        origin_y = (ys[23] + ys[24]) / 2.0
    else:
        # Fallback to mean of non-zero landmarks
        non_zero = (xs != 0) | (ys != 0)
        if not np.any(non_zero):
            return keypoints
        origin_x = np.mean(xs[non_zero])
        origin_y = np.mean(ys[non_zero])
        
    shifted_xs = np.where(xs != 0, xs - origin_x, 0.0)
    shifted_ys = np.where(ys != 0, ys - origin_y, 0.0)
    
    # Scale coordinates so that the bounding box fits in [-0.5, 0.5]
    valid_xs = shifted_xs[shifted_xs != 0]
    valid_ys = shifted_ys[shifted_ys != 0]
    
    if len(valid_xs) > 0 and len(valid_ys) > 0:
        min_x, max_x = np.min(valid_xs), np.max(valid_xs)
        min_y, max_y = np.min(valid_ys), np.max(valid_ys)
        scale = max(max_x - min_x, max_y - min_y, 1e-8)
        
        normalized_xs = shifted_xs / scale
        normalized_ys = shifted_ys / scale
    else:
        normalized_xs = shifted_xs
        normalized_ys = shifted_ys
        
    norm_kps = np.zeros(66)
    norm_kps[0::2] = normalized_xs
    norm_kps[1::2] = normalized_ys
    return norm_kps

def main():
    print("[START] Starting MediaPipe Feature Pre-Extraction & Normalization...")
    
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False)
    
    videos_dir = Path("videos")
    cache_dir = Path("keypoints_cache")
    cache_dir.mkdir(exist_ok=True)
    
    # Get all video files
    video_paths = []
    for ext in ["mp4", "avi", "mov", "mkv"]:
        video_paths.extend(glob.glob(str(videos_dir / "*" / f"*.{ext}")))
        
    print(f"Found {len(video_paths)} videos to process.")
    
    for idx, vid_path in enumerate(video_paths):
        vid_path = Path(vid_path)
        cls_name = vid_path.parent.name
        
        # Output sub-directory for this class
        out_cls_dir = cache_dir / cls_name
        out_cls_dir.mkdir(exist_ok=True)
        
        out_file_path = out_cls_dir / f"{vid_path.stem}.npy"
        if out_file_path.exists():
            print(f"[{idx+1}/{len(video_paths)}] Skipping (already cached): {vid_path.name}")
            continue
            
        print(f"[{idx+1}/{len(video_paths)}] Processing: {cls_name}/{vid_path.name}")
        
        cap = cv2.VideoCapture(str(vid_path))
        seq_keypoints = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Extract keypoints
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(frame_rgb)
            
            if result.pose_landmarks:
                kps = []
                for lm in result.pose_landmarks.landmark:
                    kps.extend([lm.x, lm.y])
                kps = np.array(kps)
            else:
                kps = np.zeros(66)
                
            # Normalize
            norm_kps = normalize_keypoints(kps)
            seq_keypoints.append(norm_kps)
            
        cap.release()
        
        if len(seq_keypoints) > 0:
            np.save(str(out_file_path), np.array(seq_keypoints))
            
    print("[SUCCESS] Feature pre-extraction complete! Cached files saved to keypoints_cache/")

if __name__ == "__main__":
    main()
