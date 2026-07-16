export interface Detection {
  id?: number;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2]
  label: 'person' | 'car';
  confidence: number;
}

export interface Track {
  id: number;
  bbox: [number, number, number, number]; // Current filtered box [x1, y1, x2, y2]
  predictedBbox?: [number, number, number, number]; // Predicted box before update
  label: 'person' | 'car';
  age: number;      // Total frames since creation
  hits: number;     // Total updates received
  streak: number;   // Consecutive frames updated
  timeSinceUpdate: number; // Frames since last detection update
  color: string;    // Custom color for visual tracking path
  history: [number, number][]; // Center points history [x, y] for trail
  status: 'active' | 'tentative' | 'lost';
}

export interface CostCell {
  trackId: number;
  detIndex: number;
  iou: number;
  cost: number; // 1 - iou
  isMatched: boolean;
}

export interface TrackerSettings {
  maxAge: number;
  minHits: number;
  iouThreshold: number;
  frameSkip: number;
  downscaleWidth: number;
}
