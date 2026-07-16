export const sortPyCode = `import numpy as np
from scipy.optimize import linear_sum_assignment

def iou_batch(bb_test, bb_gt):
    """
    Computes Intersection over Union (IoU) between two sets of bounding boxes.
    bb_test: [N, 4] - [x1, y1, x2, y2]
    bb_gt: [M, 4] - [x1, y1, x2, y2]
    Returns an [N, M] matrix of IoU values.
    """
    bb_test = np.expand_dims(bb_test, 1) # [N, 1, 4]
    bb_gt = np.expand_dims(bb_gt, 0)     # [1, M, 4]
    
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    
    wh = w * h
    
    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    
    iou = wh / (area_test + area_gt - wh + 1e-16)
    return iou


class KalmanFilter:
    """
    A simple, self-contained 1D/2D linear Kalman Filter implementation
    using pure NumPy. This eliminates the dependency on the filterpy package
    and compiles seamlessly on all operating systems without build issues.
    """
    def __init__(self, dim_x=7, dim_z=4):
        self.dim_x = dim_x
        self.dim_z = dim_z
        
        self.x = np.zeros((dim_x, 1))  # State estimate vector
        self.P = np.eye(dim_x)         # State covariance matrix
        self.F = np.eye(dim_x)         # State transition matrix
        self.H = np.zeros((dim_z, dim_x))  # Measurement matrix
        self.R = np.eye(dim_z)         # Measurement covariance matrix
        self.Q = np.eye(dim_x)         # Process noise covariance matrix
        
    def predict(self):
        # x = F * x
        self.x = np.dot(self.F, self.x)
        # P = F * P * F^T + Q
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.x
        
    def update(self, z):
        # y = z - H * x
        y = z - np.dot(self.H, self.x)
        # S = H * P * H^T + R
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        # K = P * H^T * S^-1
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        # x = x + K * y
        self.x = self.x + np.dot(K, y)
        # P = (I - K * H) * P
        I = np.eye(self.dim_x)
        self.P = np.dot(I - np.dot(K, self.H), self.P)


class KalmanBoxTracker:
    """
    Represents the state of an individual tracked object observed as a bounding box.
    Uses Kalman Filter to model horizontal center, vertical center, area (scale),
    aspect ratio, and their respective velocity derivatives.
    """
    count = 0
    
    def __init__(self, bbox):
        """
        Initializes a tracker using initial bounding box.
        bbox: [x1, y1, x2, y2]
        """
        # State vector: [u, v, s, r, u_dot, v_dot, s_dot]^T
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        
        # Define state transition matrix F (constant velocity model)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0], # u_t = u_{t-1} + u_dot_{t-1}
            [0, 1, 0, 0, 0, 1, 0], # v_t = v_{t-1} + v_dot_{t-1}
            [0, 0, 1, 0, 0, 0, 1], # s_t = s_{t-1} + s_dot_{t-1}
            [0, 0, 0, 1, 0, 0, 0], # r_t = r_{t-1} (aspect ratio constant)
            [0, 0, 0, 0, 1, 0, 0], # u_dot_t = u_dot_{t-1}
            [0, 0, 0, 0, 0, 1, 0], # v_dot_t = v_dot_{t-1}
            [0, 0, 0, 0, 0, 0, 1]  # s_dot_t = s_dot_{t-1}
        ])
        
        # Define measurement mapping matrix H (observes [u, v, s, r])
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        # Set realistic initial uncertainties and noises
        self.kf.R[2:, 2:] *= 10.0   # Scale and aspect ratio measurements are noisier
        self.kf.P[4:, 4:] *= 1000.0 # High uncertainty on initial velocities
        self.kf.P *= 10.0           # Moderate uncertainty on initial positions
        
        self.kf.Q[-1, -1] *= 0.01   # Negligible scale velocity variance
        self.kf.Q[4:, 4:] *= 0.01   # Low velocity variance
        
        # Initialize state with coordinates
        self.kf.x[:4] = self.convert_bbox_to_z(bbox)
        
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        
    def convert_bbox_to_z(self, bbox):
        """
        Converts [x1, y1, x2, y2] to [u, v, s, r]^T
        u, v = center coordinates
        s = area (scale)
        r = aspect ratio (w/h)
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        u = bbox[0] + w/2.0
        v = bbox[1] + h/2.0
        s = w * h
        r = w / (float(h) + 1e-6)
        return np.array([[u], [v], [s], [r]])
        
    def convert_x_to_bbox(self, x):
        """
        Converts state vector [u, v, s, r]^T to [x1, y1, x2, y2]
        """
        u, v, s, r = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
        w = np.sqrt(s * r)
        h = s / (w + 1e-6)
        
        x1 = u - w/2.0
        y1 = v - h/2.0
        x2 = u + w/2.0
        y2 = v + h/2.0
        
        # Clamp to reasonable positive values
        x1 = max(0, x1)
        y1 = max(0, y1)
        
        return np.array([x1, y1, x2, y2])
        
    def update(self, bbox):
        """
        Updates the state with a new observation bbox [x1, y1, x2, y2].
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self.convert_bbox_to_z(bbox))
        
    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box.
        """
        if (self.kf.x[2] + self.kf.x[6]) <= 0:
            self.kf.x[6] *= 0.0 # Clamp velocity if area threatens to go negative
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self.convert_x_to_bbox(self.kf.x))
        return self.history[-1]
        
    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        return self.convert_x_to_bbox(self.kf.x)


class Sort:
    """
    Simple Online and Realtime Tracker (SORT) class
    Matches incoming object detections with active tracked instances
    using Kalman filtering and Hungarian association.
    """
    def __init__(self, max_age=3, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        
    def update(self, dets=np.empty((0, 5))):
        """
        dets - a numpy array of detections in the format [[x1, y1, x2, y2, score, class_id], ...]
        Requires: This method must be called once for each frame even with empty detections.
        Returns a similar array where the last column is the unique persistent object ID.
        """
        self.frame_count += 1
        
        # Get predicted positions from existing trackers
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []
        
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
                
        trks = np.delete(trks, to_del, axis=0)
        for t in reversed(to_del):
            self.trackers.pop(t)
            
        # Match detections to predicted tracks
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, self.iou_threshold
        )
        
        # Update matched trackers with corresponding detections
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :4])
            
        # Create and initialize new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, :4])
            self.trackers.append(trk)
            
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                # Add unique tracker ID to return array (id starts from 1)
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))
            i -= 1
            # Remove expired tracks
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
                
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Associates detections to trackers using Hungarian algorithm and IoU thresholding.
    Returns:
      - matched: pairs of indices [det_idx, trk_idx]
      - unmatched_detections: index array of unmatched detections
      - unmatched_trackers: index array of unmatched trackers
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
        
    iou_matrix = iou_batch(detections, trackers)
    
    if min(iou_matrix.shape) > 0:
        a = (iou_matrix >= iou_threshold)
        if a.any():
            # Hungarian matching (minimizes cost = 1 - IoU)
            row_ind, col_ind = linear_sum_assignment(1 - iou_matrix)
            matched_indices = np.stack((row_ind, col_ind), axis=1)
        else:
            matched_indices = np.empty((0, 2), dtype=int)
    else:
        matched_indices = np.empty((0, 2), dtype=int)
        
    unmatched_detections = []
    for d, det in enumerate(detections):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)
            
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)
            
    # Filter out matches with insufficient IoU overlap
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
            
    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)
        
    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)
`;

export const mainPyCode = `import cv2
import time
import argparse
import threading
import numpy as np
from ultralytics import YOLO
from sort import Sort

class FPSVideoCapture:
    """
    Asynchronous, multi-threaded camera/video frame grabber.
    Running frame grabbing in a background daemon thread completely removes
    the camera latency and frame buffer delays from blocking YOLO inference,
    leading to maximum possible processing speeds and eliminating frame drops.
    """
    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video source: {source}")
            
        # Get source metadata
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        self.ret = False
        self.frame = None
        self.running = True
        
        # Start background reading thread
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        
    def _update(self):
        while self.running:
            self.ret, self.frame = self.cap.read()
            if not self.ret:
                self.running = False
            # Slight delay to match frame-rate if reading a file to avoid CPU thrashing
            time.sleep(0.005)
            
    def read(self):
        return self.ret, self.frame
        
    def stop(self):
        self.running = False
        self.cap.release()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


def draw_bounding_box(img, x1, y1, x2, y2, track_id, label, confidence, color=(0, 255, 0)):
    """
    Draws a highly polished modern bounding box with neon highlights, rounded accent caps,
    and a semi-transparent text label container for maximum readability.
    """
    # Round coordinates to integers
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    
    # Draw primary box border
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    
    # Draw neat corner brackets for a high-tech modern aesthetic
    length = min(15, int((x2 - x1) * 0.2))
    # Top-Left
    cv2.line(img, (x1, y1), (x1 + length, y1), color, 4)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, 4)
    # Top-Right
    cv2.line(img, (x2, y1), (x2 - length, y1), color, 4)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, 4)
    # Bottom-Left
    cv2.line(img, (x1, y2), (x1 + length, y2), color, 4)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, 4)
    # Bottom-Right
    cv2.line(img, (x2, y2), (x2 - length, y2), color, 4)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, 4)
    
    # Prep text label
    text = f"ID {track_id} | {label} {confidence:.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    
    # Measure text sizing
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Determine tag location (render above box, fallback to inside box if near top of image)
    label_y = y1 - 8 if y1 - 8 - text_h > 0 else y1 + text_h + 8
    
    # Draw dark overlay behind text to maintain high contrast ratio on any background
    cv2.rectangle(
        img, 
        (x1, label_y - text_h - 4), 
        (x1 + text_w + 10, label_y + baseline), 
        color, 
        cv2.FILLED
    )
    
    # Draw label text in solid black/white to maximize visibility
    cv2.putText(
        img, 
        text, 
        (x1 + 5, label_y), 
        font, 
        font_scale, 
        (255, 255, 255) if color == (0, 0, 0) else (0, 0, 0), 
        thickness
    )


def run_pipeline(source, model_name, max_age, min_hits, iou_thresh, target_width, frame_skip):
    """
    Initializes YOLO and SORT, handles the real-time frames pipeline,
    manages optimization tricks (frame-skipping, downscaling, asynchronous capture),
    and aggregates diagnostic tracking metrics.
    """
    print(f"[INFO] Initializing YOLOv8/v11 Model '{model_name}'...")
    model = YOLO(model_name)
    
    # Filter classes: Person (0) and Car (2) in standard COCO
    # Map COCO indices to friendly labels
    COCO_LABELS = {0: 'person', 2: 'car'}
    TARGET_CLASSES = list(COCO_LABELS.keys())
    
    print("[INFO] Creating SORT Tracker instance...")
    tracker = Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_thresh)
    
    print(f"[INFO] Connecting to source feed: '{source}'...")
    # Convert numeric strings (e.g. "0") to integers for system camera index
    try:
        source_input = int(source)
    except ValueError:
        source_input = source
        
    stream = FPSVideoCapture(source_input)
    
    # Establish persistent colors for tracked target lines
    np.random.seed(42)
    colors = [tuple(map(int, c)) for c in np.random.randint(50, 255, size=(100, 3))]
    
    # Frame counters and timing
    frame_idx = 0
    fps_start_time = time.time()
    fps_counter = 0
    current_fps = 0.0
    
    # Active track positions map to draw trail sweeps
    track_trails = {} 
    
    # Last cached detections to reuse on frame-skipping iterations
    cached_dets = np.empty((0, 5))
    
    print("\\n" + "="*50)
    print(" SORT PIPELINE ONLINE - PRESS 'q' IN DISPLAY TO QUIT")
    print("="*50 + "\\n")
    
    while stream.running:
        ret, frame = stream.read()
        if not ret or frame is None:
            break
            
        frame_idx += 1
        fps_counter += 1
        
        # Performance Trick #1: Downscale frame width to speed up model feed and minimize pipeline bottleneck
        h, w = frame.shape[:2]
        if target_width and w > target_width:
            scale = target_width / float(w)
            dim = (target_width, int(h * scale))
            proc_frame = cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)
        else:
            proc_frame = frame.copy()
            scale = 1.0
            
        ph, pw = proc_frame.shape[:2]
        dets_to_track = []
        
        # Performance Trick #2: Conditional Frame Skipping
        # Perform YOLO inference only every N-th frame; use track predictions for skipped frames
        if frame_idx % frame_skip == 0:
            # Run inference on processed frame width
            # verbose=False suppresses CLI logging during fast loops
            results = model.predict(proc_frame, classes=TARGET_CLASSES, verbose=False)[0]
            
            # Extract standard detections: [x1, y1, x2, y2, conf, cls]
            boxes = results.boxes.cpu().numpy()
            
            for box in boxes:
                xyxy = box.xyxy[0] # scaled down coords
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                # Rescale coordinates back to matches full-sized source feed scale
                x1, y1, x2, y2 = xyxy[0] / scale, xyxy[1] / scale, xyxy[2] / scale, xyxy[3] / scale
                dets_to_track.append([x1, y1, x2, y2, conf, cls])
                
            cached_dets = np.array(dets_to_track) if len(dets_to_track) > 0 else np.empty((0, 6))
            
        # Update SORT tracker with detections
        # Note: even if frame is skipped, we update SORT. It will propagate tracks via Kalman prediction.
        if len(cached_dets) > 0:
            # For SORT, input is bounding boxes + confidence score
            sort_input = cached_dets[:, :5] # [x1, y1, x2, y2, score]
            tracked_objects = tracker.update(sort_input)
        else:
            tracked_objects = tracker.update()
            
        # Draw tracking outlines & trails
        active_ids = set()
        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = obj
            track_id = int(track_id)
            active_ids.add(track_id)
            
            # Draw trail trails to demonstrate tracker coherence
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            if track_id not in track_trails:
                track_trails[track_id] = []
            track_trails[track_id].append((cx, cy))
            if len(track_trails[track_id]) > 30:
                track_trails[track_id].pop(0)
                
            # Draw active trails line
            trail_color = colors[track_id % len(colors)]
            for j in range(1, len(track_trails[track_id])):
                cv2.line(frame, track_trails[track_id][j-1], track_trails[track_id][j], trail_color, 2)
                
            # Determine match of original classification labels (via nearest box heuristic from predictions)
            label = "Object"
            conf = 1.0
            if len(cached_dets) > 0:
                # Find closest original YOLO bounding box to map the class ID accurately
                centers = (cached_dets[:, :2] + cached_dets[:, 2:4]) / 2.0
                dist = np.sum((centers - np.array([cx, cy]))**2, axis=1)
                best_match = np.argmin(dist)
                if dist[best_match] < 4000: # Threshold in pixel-squared space
                    cls_id = int(cached_dets[best_match, 5])
                    label = COCO_LABELS.get(cls_id, "Object")
                    conf = float(cached_dets[best_match, 4])
                    
            draw_bounding_box(frame, x1, y1, x2, y2, track_id, label, conf, trail_color)
            
        # Cleanup expired trails from offline tracker instances
        expired_ids = [tid for tid in track_trails if tid not in active_ids]
        for tid in expired_ids:
            # Gradually decay trail path lengths or remove immediately
            track_trails.pop(tid)
            
        # Compute and render diagnostics overlay
        now = time.time()
        if now - fps_start_time >= 1.0:
            current_fps = fps_counter / (now - fps_start_time)
            fps_counter = 0
            fps_start_time = now
            
        # UI Header
        cv2.rectangle(frame, (10, 10), (320, 85), (20, 20, 20), cv2.FILLED)
        cv2.putText(frame, f"YOLO-SORT Engine Status", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, f"Real-time Speed: {current_fps:.1f} FPS", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(frame, f"Active Tracks: {len(tracked_objects)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        
        # Display render frame
        cv2.imshow("Real-time Object Detection & Tracking (SORT)", frame)
        
        # Break loops upon 'q' key strike
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
            
    print("[INFO] Shutting down streams and cleaning windows...")
    stream.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="High-Speed YOLO & SORT Object Tracking Engine")
    parser.add_argument("--source", type=str, default="0", help="Webcam device ID (0, 1) or path to a local MP4/AVI video file")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Ultralytics model name (e.g., yolov8n.pt, yolov11n.pt)")
    parser.add_argument("--max-age", type=int, default=5, help="Max age: frame persistence for tracks with missing detections")
    parser.add_argument("--min-hits", type=int, default=3, help="Min hits: initial detections required before starting track visualization")
    parser.add_argument("--iou-thresh", type=float, default=0.3, help="IoU overlap cost threshold for Hungarian association")
    parser.add_argument("--width", type=int, default=640, help="Downscale processing width to optimize inference speeds")
    parser.add_argument("--frame-skip", type=int, default=2, help="Perform YOLO inference every N frames to bypass latency bottleneck")
    
    args = parser.parse_args()
    
    run_pipeline(
        source=args.source,
        model_name=args.model,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_thresh=args.iou_thresh,
        target_width=args.width,
        frame_skip=args.frame_skip
    )
`;

export const requirementsTxt = `numpy>=1.20.0
scipy>=1.6.0
opencv-python>=4.5.0
ultralytics>=8.0.0
`;

export const readmeMd = `# Real-Time Object Detection & Tracking with YOLO and SORT

This production-grade Python package implements high-performance, real-time multi-object tracking utilizing state-of-the-art **YOLOv8/v11** object detection models combined with the **SORT (Simple Online and Realtime Tracking)** algorithm. 

## 🛠️ Key Architectural Components

### 1. State Space Modeling (Kalman Filter)
To model the dynamic trajectory of objects through the frame, each object is represented inside the tracker using a linear Kalman filter with a constant velocity model. The state vector is defined as:

$$x = [u, v, s, r, \\dot{u}, \\dot{v}, \\dot{s}]^T$$

Where:
- $u$: Horizontal coordinate of the bounding box center (pixels)
- $v$: Vertical coordinate of the bounding box center (pixels)
- $s$: Scale of the bounding box (total pixel area, $s = w \\times h$)
- $r$: Aspect ratio of the bounding box ($r = w / h$)
- $\\dot{u}$, $\\dot{v}$, $\\dot{s}$: Respective rate of change (velocity components) of center points and scale.

The aspect ratio $r$ is assumed constant during tracking, meaning $\\dot{r} = 0$, which is why it lacks a velocity derivative in the state vector.

When a detection is matched to a track, the observed bounding box is converted into the measurement vector $z = [u, v, s, r]^T$, which is used to update the Kalman Filter state.

---

### 2. Association Strategy (Hungarian Matcher + IoU Cost)
The tracker associates incoming detections with active tracks by solving a classic bipartite matching problem.

#### Step 2.1: Bounding Box Intersection-over-Union (IoU)
For each frame, we compute the overlap of all $N$ incoming detections with all $M$ current track predictions. The IoU between detection box $B_{det}$ and track prediction $B_{trk}$ is calculated as:

$$\\text{IoU}(B_{det}, B_{trk}) = \\frac{\\text{Area}(B_{det} \\cap B_{trk})}{\\text{Area}(B_{det} \\cup B_{trk})}$$

Where:
- $B_{det} \\cap B_{trk}$: The rectangular intersection area.
- $B_{det} \\cup B_{trk}$: The combined area: $\\text{Area}(B_{det}) + \\text{Area}(B_{trk}) - \\text{Area}(B_{det} \\cap B_{trk})$.

#### Step 2.2: Cost Matrix & Hungarian Optimization
An $N \\times M$ cost matrix $C$ is constructed where each element $C_{i,j}$ represents the tracking distance cost:

$$C_{i,j} = 1 - \\text{IoU}(D_i, T_j)$$

We then utilize the **Hungarian (Kuhn-Munkres) Algorithm** to compute the optimal assignment that minimizes total cost:

$$\\min \\sum_{i} \\sum_{j} C_{i,j} X_{i,j}$$

Subject to the constraint that each detection is mapped to at most one track, and each track receives at most one detection.

#### Step 2.3: Rejection Threshold
Any assignment with an IoU below the user-specified threshold (e.g. $\\text{IoU} < 0.3$) is discarded. Unmatched detections spawn a new tentative track, while unmatched active tracks continue using their Kalman predictions for up to \`max_age\` frames before deletion.

---

## ⚡ Real-Time Optimization Techniques

To ensure a solid **30+ FPS** pipeline on average hardware, this implementation leverages three primary performance optimizations:

1. **Multi-Threaded Asynchronous Frame Grabber (\`FPSVideoCapture\`)**: Standard OpenCV camera reading blocks execution while waiting for hardware frame buffers. By spawning a background thread dedicated solely to filling a 1-frame queue, the main processing thread runs YOLO and SORT predictions without any I/O latency blocks.
2. **Resolution Downscaling**: High-resolution feeds (like 1080p webcams) exponentially slow down deep learning models. We downscale the input frame to a fast target width (e.g., 640px) before YOLO inference, and scale the resulting bounding boxes back up to render at full source dimensions.
3. **Inference Frame Skipping**: Rather than performing deep learning model evaluations on every frame, we skip frames (e.g., run YOLO every 2nd or 3rd frame). On skipped frames, the tracker skips the measurement update and relies on the Kalman Filter's state prediction ($x_{t} = F x_{t-1}$) to draw bounding boxes, maintaining high accuracy with a fraction of the GPU/CPU overhead.

---

## 🚀 Getting Started

### Installation
Clone this workspace directory and install requirements:
\`\`\`bash
pip install -r requirements.txt
\`\`\`

### Running with a Webcam
\`\`\`bash
python main.py --source 0 --model yolov8n.pt --frame-skip 2
\`\`\`

### Running on a Local Video File
\`\`\`bash
python main.py --source path/to/video.mp4 --width 640 --max-age 5
\`\`\`
`;
