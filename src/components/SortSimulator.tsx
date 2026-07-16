import React, { useState, useEffect, useRef } from 'react';
import { Play, Pause, RotateCcw, StepForward, Settings2, Eye, Table2, Info } from 'lucide-react';
import { Detection, Track, CostCell, TrackerSettings } from '../types';

// Simple matrix helper to calculate IoU between two bounding boxes [x1, y1, x2, y2]
function getIoU(boxA: [number, number, number, number], boxB: [number, number, number, number]): number {
  const x1 = Math.max(boxA[0], boxB[0]);
  const y1 = Math.max(boxA[1], boxB[1]);
  const x2 = Math.min(boxA[2], boxB[2]);
  const y2 = Math.min(boxA[3], boxB[3]);

  const intersectionArea = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (intersectionArea === 0) return 0;

  const areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]);
  const areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]);
  const unionArea = areaA + areaB - intersectionArea;

  return unionArea > 0 ? intersectionArea / unionArea : 0;
}

// Basic implementation of the Hungarian matching for tracking association
// Maps N detections to M tracks based on IoU threshold
function associateDetections(
  detections: Detection[],
  tracks: Track[],
  iouThreshold: number
): { matches: [number, number][]; unmatchedDets: number[]; unmatchedTracks: number[]; costCells: CostCell[] } {
  const costCells: CostCell[] = [];
  const matches: [number, number][] = [];
  const unmatchedDets: number[] = [];
  const unmatchedTracks: number[] = [];

  // Generate cost cells
  for (let d = 0; d < detections.length; d++) {
    for (let t = 0; t < tracks.length; t++) {
      const iou = getIoU(detections[d].bbox, tracks[t].predictedBbox || tracks[t].bbox);
      costCells.push({
        trackId: tracks[t].id,
        detIndex: d,
        iou,
        cost: 1 - iou,
        isMatched: false,
      });
    }
  }

  // Greedy match for simplicity & reliability in the web visualizer
  // Sort costs ascending (highest IoU first)
  const sortedCosts = [...costCells].sort((a, b) => b.iou - a.iou);
  const matchedDets = new Set<number>();
  const matchedTracks = new Set<number>();

  for (const cell of sortedCosts) {
    if (cell.iou < iouThreshold) continue;
    if (matchedDets.has(cell.detIndex) || matchedTracks.has(cell.trackId)) continue;

    matchedDets.add(cell.detIndex);
    matchedTracks.add(cell.trackId);
    matches.push([cell.detIndex, cell.trackId]);
    cell.isMatched = true;
  }

  // Record unmatched detections and tracks
  for (let d = 0; d < detections.length; d++) {
    if (!matchedDets.has(d)) {
      unmatchedDets.push(d);
    }
  }

  for (let t = 0; t < tracks.length; t++) {
    if (!matchedTracks.has(tracks[t].id)) {
      unmatchedTracks.push(tracks[t].id);
    }
  }

  return { matches, unmatchedDets, unmatchedTracks, costCells };
}

// Kalman Filter implementation in TypeScript for 2D bounding boxes [cx, cy, w, h]
class TSKalmanBox {
  // State vector x: [cx, cy, w, h, vx, vy]
  public x: [number, number, number, number, number, number];
  // Process noise Q (how much the velocity changes over frames)
  private q: number = 0.05;
  // Measurement noise R (how noisy the sensor detections are)
  private r: number = 4.0;

  constructor(bbox: [number, number, number, number], vx = 0, vy = 0) {
    const w = bbox[2] - bbox[0];
    const h = bbox[3] - bbox[1];
    const cx = bbox[0] + w / 2;
    const cy = bbox[1] + h / 2;
    this.x = [cx, cy, w, h, vx, vy];
  }

  public predict() {
    // Constant velocity model prediction
    this.x[0] += this.x[4]; // cx = cx + vx
    this.x[1] += this.x[5]; // cy = cy + vy
    // width and height remain roughly identical with some velocity decay
    return this.getBbox();
  }

  public update(zBbox: [number, number, number, number]) {
    const wMeas = zBbox[2] - zBbox[0];
    const hMeas = zBbox[3] - zBbox[1];
    const cxMeas = zBbox[0] + wMeas / 2;
    const cyMeas = zBbox[1] + hMeas / 2;

    // Measurement vector z: [cxMeas, cyMeas, wMeas, hMeas]
    // Simple alpha-beta update coefficient representing Kalman Gain
    const alpha = 0.65; // Position correction weight
    const beta = 0.35;  // Velocity estimation weight

    const dx = cxMeas - this.x[0];
    const dy = cyMeas - this.x[1];

    // Correction
    this.x[0] += alpha * dx;
    this.x[1] += alpha * dy;
    this.x[2] += 0.5 * (wMeas - this.x[2]);
    this.x[3] += 0.5 * (hMeas - this.x[3]);

    // Update velocity state based on distance offset
    this.x[4] += beta * dx;
    this.x[5] += beta * dy;

    // Dampen extreme speed spikes
    const maxSpeed = 15;
    this.x[4] = Math.max(-maxSpeed, Math.min(maxSpeed, this.x[4]));
    this.x[5] = Math.max(-maxSpeed, Math.min(maxSpeed, this.x[5]));
  }

  public getBbox(): [number, number, number, number] {
    const cx = this.x[0];
    const cy = this.x[1];
    const halfW = this.x[2] / 2;
    const halfH = this.x[3] / 2;
    return [cx - halfW, cy - halfH, cx + halfW, cy + halfH];
  }
}

export default function SortSimulator() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Settings
  const [settings, setSettings] = useState<TrackerSettings>({
    maxAge: 4,
    minHits: 2,
    iouThreshold: 0.3,
    frameSkip: 1, // 1 = Detect every frame, 2 = skip every second frame, etc.
    downscaleWidth: 640,
  });

  // Controls
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [scenario, setScenario] = useState<'highway' | 'intersection' | 'manual'>('highway');
  const [showKalman, setShowKalman] = useState<boolean>(true);
  const [showTrails, setShowTrails] = useState<boolean>(true);
  const [showMetrics, setShowMetrics] = useState<boolean>(true);
  const [sensorNoise, setSensorNoise] = useState<number>(3); // sensor noise in pixels

  // Simulated physical objects
  interface SimObject {
    id: string;
    label: 'person' | 'car';
    cx: number;
    cy: number;
    w: number;
    h: number;
    vx: number;
    vy: number;
    color: string;
  }

  const [simObjects, setSimObjects] = useState<SimObject[]>([]);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [costCells, setCostCells] = useState<CostCell[]>([]);
  const [frameCount, setFrameCount] = useState<number>(0);
  const [nextTrackId, setNextTrackId] = useState<number>(1);

  // Keep a ref to tracking states and Kalman filters to persist across renders
  const kalmanFiltersRef = useRef<{ [trackId: number]: TSKalmanBox }>({});
  const tracksRef = useRef<Track[]>([]);

  // Manual Draw State
  const [isDrawing, setIsDrawing] = useState<boolean>(false);
  const [drawStart, setDrawStart] = useState<{ x: number; y: number } | null>(null);
  const [currentMousePos, setCurrentMousePos] = useState<{ x: number; y: number } | null>(null);

  // Generate starting entities for a chosen scenario
  const resetScenario = (selectedScenario: typeof scenario) => {
    setFrameCount(0);
    setNextTrackId(1);
    kalmanFiltersRef.current = {};
    setTracks([]);
    tracksRef.current = [];

    if (selectedScenario === 'highway') {
      setSimObjects([
        { id: 'c1', label: 'car', cx: 50, cy: 120, w: 75, h: 42, vx: 3.2, vy: 0, color: '#22d3ee' },
        { id: 'c2', label: 'car', cx: 750, cy: 260, w: 80, h: 45, vx: -4.1, vy: 0, color: '#f43f5e' },
        { id: 'c3', label: 'car', cx: -150, cy: 160, w: 70, h: 40, vx: 2.5, vy: 0, color: '#a855f7' },
      ]);
    } else if (selectedScenario === 'intersection') {
      setSimObjects([
        { id: 'p1', label: 'person', cx: 200, cy: 50, w: 24, h: 50, vx: 0.4, vy: 1.1, color: '#10b981' },
        { id: 'p2', label: 'person', cx: 600, cy: 350, w: 24, h: 50, vx: -0.6, vy: -1.0, color: '#fbbf24' },
        { id: 'c1', label: 'car', cx: 50, cy: 180, w: 75, h: 42, vx: 3.5, vy: 0, color: '#3b82f6' },
      ]);
    } else {
      setSimObjects([]); // Manual mode: User clicks to draw boxes
    }
  };

  // Re-initialize scenario on swap
  useEffect(() => {
    resetScenario(scenario);
  }, [scenario]);

  // Main simulation loop
  useEffect(() => {
    if (!isPlaying) return;

    const timer = setInterval(() => {
      runIteration();
    }, 100);

    return () => clearInterval(timer);
  }, [isPlaying, simObjects, detections, settings, sensorNoise, scenario]);

  const runIteration = () => {
    setFrameCount((prev) => prev + 1);

    // 1. PHYSICAL SIMULATION
    // Move physical objects
    let updatedSimObjs = simObjects.map((obj) => {
      let nextCx = obj.cx + obj.vx;
      let nextCy = obj.cy + obj.vy;

      // Wrap around logic or boundary bounce
      if (scenario === 'highway') {
        if (obj.vx > 0 && nextCx - obj.w / 2 > 850) {
          nextCx = -obj.w / 2;
        } else if (obj.vx < 0 && nextCx + obj.w / 2 < -50) {
          nextCx = 850 + obj.w / 2;
        }
      } else if (scenario === 'intersection') {
        if (nextCx < -30 || nextCx > 830 || nextCy < -30 || nextCy > 430) {
          // Respawn on opposite side
          if (obj.label === 'car') {
            nextCx = -obj.w / 2;
            nextCy = 180;
          } else {
            nextCx = Math.random() > 0.5 ? 200 : 600;
            nextCy = nextCy > 200 ? 20 : 380;
          }
        }
      }
      return { ...obj, cx: nextCx, cy: nextCy };
    });

    setSimObjects(updatedSimObjs);

    // 2. DETECTOR SIMULATION (e.g. YOLO Output with sensory noise)
    const rawDetections: Detection[] = [];
    const shouldDetect = frameCount % settings.frameSkip === 0;

    if (shouldDetect && scenario !== 'manual') {
      updatedSimObjs.forEach((obj) => {
        // Simulation of occlusion: Large bridge in middle of highway (x: 350 to 450)
        const isOccluded = scenario === 'intersection' && obj.cx > 330 && obj.cx < 460;
        if (isOccluded) return; // YOLO misses detection

        // Introduce random Gaussian noise to imitate realistic camera tracking
        const noiseX = (Math.random() - 0.5) * sensorNoise;
        const noiseY = (Math.random() - 0.5) * sensorNoise;

        const x1 = obj.cx - obj.w / 2 + noiseX;
        const y1 = obj.cy - obj.h / 2 + noiseY;
        const x2 = obj.cx + obj.w / 2 + noiseX;
        const y2 = obj.cy + obj.h / 2 + noiseY;

        rawDetections.push({
          bbox: [x1, y1, x2, y2],
          label: obj.label,
          confidence: parseFloat((0.85 + Math.random() * 0.13).toFixed(2)),
        });
      });
      setDetections(rawDetections);
    } else if (!shouldDetect) {
      // Retain existing detections to visualize frame skip, but trigger no "new" sensor detections
    }

    // 3. SORT MULTI-TARGET TRACKER UPDATE
    updateSORTTracker(rawDetections, shouldDetect);
  };

  const updateSORTTracker = (currentDets: Detection[], isDetectionFrame: boolean) => {
    let currentTracks = [...tracksRef.current];

    // Predict phase: Run Kalman predictions for all currently active or tentative tracks
    currentTracks.forEach((trk) => {
      const kf = kalmanFiltersRef.current[trk.id];
      if (kf) {
        trk.predictedBbox = kf.predict();
        trk.age += 1;
        trk.timeSinceUpdate += 1;
        trk.status = trk.timeSinceUpdate > 0 ? 'lost' : trk.status;
      }
    });

    let assignedMatches: [number, number][] = [];
    let unmatchedDets: number[] = [];
    let unmatchedTrks: number[] = [];

    if (isDetectionFrame) {
      // Associate raw sensor outputs with tracked filters
      const association = associateDetections(currentDets, currentTracks, settings.iouThreshold);
      assignedMatches = association.matches;
      unmatchedDets = association.unmatchedDets;
      unmatchedTrks = association.unmatchedTracks;
      setCostCells(association.costCells);

      // A: Update successfully matched tracks with new sensory observations
      assignedMatches.forEach(([detIdx, trackId]) => {
        const trackIdx = currentTracks.findIndex((t) => t.id === trackId);
        const det = currentDets[detIdx];
        if (trackIdx !== -1 && det) {
          const trk = currentTracks[trackIdx];
          const kf = kalmanFiltersRef.current[trackId];
          if (kf) {
            kf.update(det.bbox);
            const filteredBbox = kf.getBbox();

            trk.bbox = filteredBbox;
            trk.timeSinceUpdate = 0;
            trk.hits += 1;
            trk.streak += 1;

            // Track Trails mapping
            const cx = (filteredBbox[0] + filteredBbox[2]) / 2;
            const cy = (filteredBbox[1] + filteredBbox[3]) / 2;
            trk.history.push([cx, cy]);
            if (trk.history.length > 25) trk.history.shift();

            // Promotion rule: Confirm track if min_hits streak achieved
            if (trk.hits >= settings.minHits) {
              trk.status = 'active';
            }
          }
        }
      });

      // B: Initialize new tracks for unmatched detections
      unmatchedDets.forEach((detIdx) => {
        const det = currentDets[detIdx];
        if (det) {
          const trackId = nextTrackId;
          setNextTrackId((prev) => prev + 1);

          // Instantiate a fresh Kalman filter state
          const initialVelocityX = scenario === 'highway' ? (det.bbox[0] < 400 ? 3.0 : -4.0) : 0;
          const kf = new TSKalmanBox(det.bbox, initialVelocityX, 0);
          kalmanFiltersRef.current[trackId] = kf;

          const cx = (det.bbox[0] + det.bbox[2]) / 2;
          const cy = (det.bbox[1] + det.bbox[3]) / 2;

          const randomColor = `hsl(${Math.floor(Math.random() * 360)}, 85%, 60%)`;

          const newTrack: Track = {
            id: trackId,
            bbox: det.bbox,
            label: det.label,
            age: 1,
            hits: 1,
            streak: 1,
            timeSinceUpdate: 0,
            color: randomColor,
            history: [[cx, cy]],
            status: settings.minHits <= 1 ? 'active' : 'tentative',
          };

          currentTracks.push(newTrack);
        }
      });
    } else {
      // In skipped frames, bypass the measurement phase.
      // Use the pure predicted Kalman bounding box as our track box.
      currentTracks.forEach((trk) => {
        if (trk.predictedBbox) {
          trk.bbox = trk.predictedBbox;
          // Plot the predicted coordinates into the trail history
          const cx = (trk.bbox[0] + trk.bbox[2]) / 2;
          const cy = (trk.bbox[1] + trk.bbox[3]) / 2;
          trk.history.push([cx, cy]);
          if (trk.history.length > 25) trk.history.shift();
        }
      });
    }

    // C: Clean up old expired tracks that exceed max_age threshold
    const prunedTracks = currentTracks.filter((trk) => {
      const keep = trk.timeSinceUpdate <= settings.maxAge;
      if (!keep) {
        delete kalmanFiltersRef.current[trk.id];
      }
      return keep;
    });

    setTracks(prunedTracks);
    tracksRef.current = prunedTracks;
  };

  // Render Frame on Canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Clear Canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw Background Grid / Roadways
    ctx.fillStyle = '#0f172a'; // slate 900
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Render road lane markings if highway
    if (scenario === 'highway') {
      ctx.fillStyle = '#1e293b'; // slate 800 lane pavement
      ctx.fillRect(0, 80, canvas.width, 240);

      ctx.strokeStyle = '#e2e8f0'; // dashed white lines
      ctx.lineWidth = 2;
      ctx.setLineDash([15, 15]);
      ctx.beginPath();
      ctx.moveTo(0, 150);
      ctx.lineTo(canvas.width, 150);
      ctx.moveTo(0, 220);
      ctx.lineTo(canvas.width, 220);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineWidth = 1;

      // Draw bridge barrier for Occlusion demonstration
      ctx.fillStyle = 'rgba(51, 65, 85, 0.9)'; // Slate 700 bridge block
      ctx.strokeStyle = '#475569';
      ctx.fillRect(350, 60, 100, 280);
      ctx.strokeRect(350, 60, 100, 280);

      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px monospace';
      ctx.fillText('OCCLUSION', 372, 180);
      ctx.fillText('BRIDGE', 381, 195);
    } else if (scenario === 'intersection') {
      // Intersection pavement lanes
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(150, 0, 150, canvas.height);
      ctx.fillRect(0, 140, canvas.width, 140);

      // Zebra crosswalk markings
      ctx.fillStyle = '#475569';
      for (let i = 0; i < 6; i++) {
        ctx.fillRect(160 + i * 22, 105, 12, 30);
        ctx.fillRect(160 + i * 22, 285, 12, 30);
      }
    }

    // 1. DRAW TRAILS (HISTORIC TRAILS)
    if (showTrails) {
      tracks.forEach((trk) => {
        if (trk.status !== 'active') return;
        ctx.strokeStyle = trk.color;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        for (let i = 0; i < trk.history.length; i++) {
          const pt = trk.history[i];
          if (i === 0) ctx.moveTo(pt[0], pt[1]);
          else ctx.lineTo(pt[0], pt[1]);
        }
        ctx.stroke();

        // Draw small dot on historic steps
        trk.history.forEach((pt) => {
          ctx.fillStyle = trk.color;
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], 3, 0, Math.PI * 2);
          ctx.fill();
        });
      });
    }

    // 2. DRAW KALMAN PREDICTIONS (BLUE DOTTED OUTLINES)
    if (showKalman) {
      tracks.forEach((trk) => {
        if (trk.predictedBbox) {
          const [px1, py1, px2, py2] = trk.predictedBbox;
          ctx.strokeStyle = '#38bdf8'; // Sky 400
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          ctx.strokeRect(px1, py1, px2 - px1, py2 - py1);
          ctx.setLineDash([]);

          ctx.fillStyle = '#38bdf8';
          ctx.font = '8px sans-serif';
          ctx.fillText(`KF Pred ID ${trk.id}`, px1 + 4, py1 - 4);
        }
      });
    }

    // 3. DRAW GROUND TRUTH SIMULATED PHYSICAL OBJECTS
    if (scenario !== 'manual') {
      simObjects.forEach((obj) => {
        ctx.fillStyle = 'rgba(71, 85, 105, 0.4)'; // Semitransparent slate filling
        ctx.strokeStyle = '#64748b';
        ctx.lineWidth = 1.5;
        const x = obj.cx - obj.w / 2;
        const y = obj.cy - obj.h / 2;
        ctx.fillRect(x, y, obj.w, obj.h);
        ctx.strokeRect(x, y, obj.w, obj.h);

        // Render mini label for physical reference
        ctx.fillStyle = '#94a3b8';
        ctx.font = '9px monospace';
        ctx.fillText(`GT:${obj.label}`, x + 2, y + obj.h - 4);
      });
    }

    // 4. DRAW SENSOR DETECTIONS (RED OUTLINES)
    detections.forEach((det) => {
      const [dx1, dy1, dx2, dy2] = det.bbox;
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.65)'; // Transparent Red 500
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 3]);
      ctx.strokeRect(dx1, dy1, dx2 - dx1, dy2 - dy1);
      ctx.setLineDash([]);
    });

    // 5. DRAW TRACKS (CONFIRMED MULTI-TARGET NEON HIGHLIGHTS)
    tracks.forEach((trk) => {
      if (trk.status !== 'active' && trk.status !== 'tentative') return;

      const [tx1, ty1, tx2, ty2] = trk.bbox;
      const tw = tx2 - tx1;
      const th = ty2 - ty1;

      // Make tentative targets slightly faded
      const opacity = trk.status === 'tentative' ? '0.35' : '1.0';
      ctx.strokeStyle = trk.color;
      ctx.lineWidth = trk.status === 'tentative' ? 1.5 : 2.5;

      // Draw bounding box
      ctx.strokeRect(tx1, ty1, tw, th);

      // Draw high-contrast details
      ctx.fillStyle = trk.color;
      ctx.font = 'bold 11px sans-serif';
      const labelText = `ID ${trk.id} | ${trk.label.toUpperCase()}`;
      ctx.fillText(labelText, tx1 + 4, ty1 - 6);

      // Highlight status tag if tentative
      if (trk.status === 'tentative') {
        ctx.fillStyle = '#fbbf24'; // Amber
        ctx.font = '8px sans-serif';
        ctx.fillText('TENTATIVE', tx1 + 4, ty1 + 12);
      }
    });

    // 6. DRAW MANUAL MOUSE DRAGGING BOX
    if (isDrawing && drawStart && currentMousePos) {
      const x1 = Math.min(drawStart.x, currentMousePos.x);
      const y1 = Math.min(drawStart.y, currentMousePos.y);
      const x2 = Math.max(drawStart.x, currentMousePos.x);
      const y2 = Math.max(drawStart.y, currentMousePos.y);

      ctx.strokeStyle = '#f43f5e'; // Rose 500
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.setLineDash([]);

      ctx.fillStyle = '#f43f5e';
      ctx.font = '10px monospace';
      ctx.fillText('DRAWING MANUAL DETECTION', x1 + 4, y1 - 4);
    }
  }, [simObjects, detections, tracks, showKalman, showTrails, scenario, isDrawing, drawStart, currentMousePos]);

  // Handle Manual Canvas Clicks/Drawing
  const getMouseCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    // Compensate for CSS scaling of canvas element
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    return { x: Math.round(x), y: Math.round(y) };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (scenario !== 'manual') return;
    setIsDrawing(true);
    const coords = getMouseCoords(e);
    setDrawStart(coords);
    setCurrentMousePos(coords);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDrawing) return;
    setCurrentMousePos(getMouseCoords(e));
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDrawing || !drawStart) return;
    setIsDrawing(false);

    const endCoords = getMouseCoords(e);
    const x1 = Math.min(drawStart.x, endCoords.x);
    const y1 = Math.min(drawStart.y, endCoords.y);
    const x2 = Math.max(drawStart.x, endCoords.x);
    const y2 = Math.max(drawStart.y, endCoords.y);

    const width = x2 - x1;
    const height = y2 - y1;

    // Discard tiny click slips
    if (width > 15 && height > 15) {
      const newDet: Detection = {
        bbox: [x1, y1, x2, y2],
        label: width > height ? 'car' : 'person',
        confidence: 0.95,
      };

      const nextDets = [...detections, newDet];
      setDetections(nextDets);

      // Trigger tracking update on new raw click input immediately
      updateSORTTracker(nextDets, true);
    }

    setDrawStart(null);
    setCurrentMousePos(null);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 text-slate-100" id="sort-simulator-workspace">
      {/* LEFT: Canvas Viewport & Controls (8 cols) */}
      <div className="lg:col-span-8 space-y-6">
        {/* Canvas Visualizer Card */}
        <div className="bg-slate-950 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl relative" id="canvas-card">
          {/* Header */}
          <div className="bg-slate-900 px-5 py-4 flex flex-wrap items-center justify-between border-b border-slate-800 gap-4">
            <div className="flex items-center gap-3">
              <span className="flex h-2.5 w-2.5 relative">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-emerald-500" />
              </span>
              <div>
                <h3 className="font-sans font-medium text-sm text-slate-200">Interactive tracker.bin</h3>
                <p className="text-xs text-slate-500">Frame: {frameCount} | Active Tracks: {tracks.filter(t => t.status === 'active').length}</p>
              </div>
            </div>

            {/* Scenario Picker */}
            <div className="flex bg-slate-950 border border-slate-800 p-0.5 rounded-lg text-xs" id="scenario-selector">
              <button
                onClick={() => setScenario('highway')}
                className={`px-3 py-1.5 rounded-md transition duration-150 ${scenario === 'highway' ? 'bg-indigo-600 text-white font-medium' : 'text-slate-400 hover:text-slate-200'}`}
              >
                Highway Feed
              </button>
              <button
                onClick={() => setScenario('intersection')}
                className={`px-3 py-1.5 rounded-md transition duration-150 ${scenario === 'intersection' ? 'bg-indigo-600 text-white font-medium' : 'text-slate-400 hover:text-slate-200'}`}
              >
                Intersection (Bridge)
              </button>
              <button
                onClick={() => setScenario('manual')}
                className={`px-3 py-1.5 rounded-md transition duration-150 ${scenario === 'manual' ? 'bg-indigo-600 text-white font-medium' : 'text-slate-400 hover:text-slate-200'}`}
              >
                Manual Feed (Draw)
              </button>
            </div>
          </div>

          {/* Interactive HTML Canvas */}
          <div className="relative bg-slate-900 border-b border-slate-800" id="canvas-viewport">
            <canvas
              ref={canvasRef}
              width={800}
              height={360}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              className={`w-full block ${scenario === 'manual' ? 'cursor-crosshair' : 'cursor-default'}`}
              id="tracker-visual-canvas"
            />

            {/* Overlay notification for Manual Mode drawing */}
            {scenario === 'manual' && detections.length === 0 && (
              <div className="absolute inset-x-0 top-1/2 -translate-y-1/2 flex justify-center pointer-events-none px-4">
                <div className="bg-slate-950/95 border border-slate-800 px-6 py-4 rounded-xl shadow-2xl max-w-sm text-center">
                  <Info className="w-6 h-6 text-indigo-400 mx-auto mb-2" />
                  <h4 className="text-sm font-sans font-medium text-slate-200 mb-1">Canvas Sandbox Mode</h4>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Click and drag inside the dark viewport to draw rectangular object detections (B_det). The live Hungarian loop will calculate Kalman updates instantly!
                  </p>
                </div>
              </div>
            )}
          </div>

          {/* Visual Overlay Panel Controls */}
          <div className="bg-slate-900/90 px-5 py-3.5 flex flex-wrap gap-4 items-center justify-between text-xs border-t border-slate-800">
            <div className="flex flex-wrap gap-4">
              <label className="flex items-center gap-2 text-slate-400 hover:text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showKalman}
                  onChange={(e) => setShowKalman(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-950 text-indigo-600 focus:ring-indigo-600"
                />
                <span>Show Kalman Predictions</span>
              </label>
              <label className="flex items-center gap-2 text-slate-400 hover:text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showTrails}
                  onChange={(e) => setShowTrails(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-950 text-indigo-600 focus:ring-indigo-600"
                />
                <span>Show Tracking Trails</span>
              </label>
              <label className="flex items-center gap-2 text-slate-400 hover:text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showMetrics}
                  onChange={(e) => setShowMetrics(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-950 text-indigo-600 focus:ring-indigo-600"
                />
                <span>Show Diagnostics Info</span>
              </label>
            </div>

            <div className="flex items-center gap-1.5" id="simulation-playback-controls">
              <button
                onClick={() => setIsPlaying(!isPlaying)}
                className={`p-2 rounded-lg border transition duration-150 ${isPlaying ? 'bg-amber-600 border-amber-500 text-white hover:bg-amber-500' : 'bg-indigo-600 border-indigo-500 text-white hover:bg-indigo-500'}`}
                title={isPlaying ? 'Pause' : 'Play'}
                id="play-pause-btn"
              >
                {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              </button>
              <button
                onClick={runIteration}
                disabled={isPlaying}
                className="p-2 rounded-lg border border-slate-700 bg-slate-950 text-slate-300 hover:text-white hover:bg-slate-900 transition duration-150 disabled:opacity-40 disabled:cursor-not-allowed"
                title="Single Frame Step"
                id="step-forward-btn"
              >
                <StepForward className="w-4 h-4" />
              </button>
              <button
                onClick={() => {
                  resetScenario(scenario);
                  setDetections([]);
                }}
                className="p-2 rounded-lg border border-slate-700 bg-slate-950 text-slate-300 hover:text-white hover:bg-slate-900 transition duration-150"
                title="Reset Scenario"
                id="reset-btn"
              >
                <RotateCcw className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>

        {/* Target Association cost matrix table */}
        {showMetrics && (
          <div className="bg-slate-950 border border-slate-800 rounded-2xl p-5 shadow-lg space-y-4" id="cost-matrix-card">
            <h4 className="text-sm font-sans font-medium text-slate-200 flex items-center gap-2">
              <Table2 className="w-4 h-4 text-cyan-400" />
              Bipartite Cost Matrix: Cost = 1 - IoU(D, T)
            </h4>
            {costCells.length === 0 ? (
              <p className="text-xs text-slate-500">No active tracks or current frame detections available to compute association costs.</p>
            ) : (
              <div className="overflow-x-auto" id="cost-matrix-scroller">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 font-mono">
                      <th className="py-2 px-3">Detection ID / Track ID</th>
                      {Array.from(new Set(costCells.map((c) => c.trackId))).map((tid) => (
                        <th key={tid} className="py-2 px-3 text-center">Track {tid}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 font-mono">
                    {Array.from(new Set(costCells.map((c) => c.detIndex))).map((detIdx) => (
                      <tr key={detIdx} className="hover:bg-slate-900/50">
                        <td className="py-2.5 px-3 font-semibold text-slate-300">
                          Det {detIdx} <span className="text-[10px] text-slate-500">({detections[detIdx]?.label})</span>
                        </td>
                        {Array.from(new Set(costCells.map((c) => c.trackId))).map((tid) => {
                          const cell = costCells.find((c) => c.detIndex === detIdx && c.trackId === tid);
                          if (!cell) return <td key={tid} className="py-2 px-3 text-center text-slate-600">-</td>;
                          return (
                            <td
                              key={tid}
                              className={`py-2 px-3 text-center ${
                                cell.isMatched
                                  ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 font-bold'
                                  : cell.iou < settings.iouThreshold
                                  ? 'text-red-400 bg-red-950/10'
                                  : 'text-slate-400'
                              }`}
                            >
                              <div>Cost: {cell.cost.toFixed(2)}</div>
                              <div className="text-[10px] opacity-75">IoU: {cell.iou.toFixed(2)}</div>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="flex gap-4 mt-3 text-[10px] text-slate-500 justify-end">
                  <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 bg-emerald-500/20 border border-emerald-500/40 rounded" /> Matched Track</span>
                  <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 bg-red-950/20 border border-red-500/20 rounded" /> Rejected Overlap (Cost &gt; {1 - settings.iouThreshold})</span>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* RIGHT: Tracker Tuning Panel (4 cols) */}
      <div className="lg:col-span-4 space-y-6">
        <div className="bg-slate-950 border border-slate-800 rounded-2xl p-6 shadow-xl space-y-6" id="tuning-panel-card">
          <div className="flex items-center gap-2 mb-2">
            <Settings2 className="w-5 h-5 text-indigo-400" />
            <h3 className="font-sans font-medium text-base text-slate-200">Hyper-Parameter Tuning</h3>
          </div>

          {/* Slider: IoU Threshold */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <span className="text-slate-300 font-medium">IoU Association Threshold</span>
              <span className="text-indigo-400 font-mono font-semibold">{settings.iouThreshold}</span>
            </div>
            <input
              type="range"
              min="0.1"
              max="0.8"
              step="0.05"
              value={settings.iouThreshold}
              onChange={(e) => setSettings({ ...settings, iouThreshold: parseFloat(e.target.value) })}
              className="w-full accent-indigo-500 cursor-pointer h-1.5 bg-slate-800 rounded-lg appearance-none"
              id="iou-threshold-slider"
            />
            <p className="text-[10px] text-slate-500 leading-relaxed">
              The minimum bounding box overlap required to link a detection to an existing track. Lower values handle fast objects well but increase ID switches.
            </p>
          </div>

          {/* Slider: Max Age */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <span className="text-slate-300 font-medium">Max Age (Frames)</span>
              <span className="text-indigo-400 font-mono font-semibold">{settings.maxAge}</span>
            </div>
            <input
              type="range"
              min="1"
              max="12"
              step="1"
              value={settings.maxAge}
              onChange={(e) => setSettings({ ...settings, maxAge: parseInt(e.target.value, 10) })}
              className="w-full accent-indigo-500 cursor-pointer h-1.5 bg-slate-800 rounded-lg appearance-none"
              id="max-age-slider"
            />
            <p className="text-[10px] text-slate-500 leading-relaxed">
              How many frames a track's Kalman filter continues making predictions in the absence of sensor detections. Essential for maintaining ID consistency during short occlusions.
            </p>
          </div>

          {/* Slider: Min Hits */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <span className="text-slate-300 font-medium">Min Hits</span>
              <span className="text-indigo-400 font-mono font-semibold">{settings.minHits}</span>
            </div>
            <input
              type="range"
              min="1"
              max="5"
              step="1"
              value={settings.minHits}
              onChange={(e) => setSettings({ ...settings, minHits: parseInt(e.target.value, 10) })}
              className="w-full accent-indigo-500 cursor-pointer h-1.5 bg-slate-800 rounded-lg appearance-none"
              id="min-hits-slider"
            />
            <p className="text-[10px] text-slate-500 leading-relaxed">
              Number of consecutive frame detections required before promoting a tentative track to "Confirmed" status. Helps filter out false positive camera glitches.
            </p>
          </div>

          {/* Slider: Frame Skip */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <span className="text-slate-300 font-medium">YOLO Frame Skipping</span>
              <span className="text-indigo-400 font-mono font-semibold">Every {settings.frameSkip} Frame(s)</span>
            </div>
            <input
              type="range"
              min="1"
              max="4"
              step="1"
              value={settings.frameSkip}
              onChange={(e) => setSettings({ ...settings, frameSkip: parseInt(e.target.value, 10) })}
              className="w-full accent-indigo-500 cursor-pointer h-1.5 bg-slate-800 rounded-lg appearance-none"
              id="frame-skip-slider"
            />
            <p className="text-[10px] text-slate-500 leading-relaxed">
              Simulates running deep-learning inference every N-th frame. In skipped frames, SORT is updated purely using fast Kalman predictions, maximizing CPU speeds.
            </p>
          </div>

          {/* Slider: Sensor Noise */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <span className="text-slate-300 font-medium">Sensor Noise Level</span>
              <span className="text-indigo-400 font-mono font-semibold">{sensorNoise}px</span>
            </div>
            <input
              type="range"
              min="0"
              max="15"
              step="1"
              value={sensorNoise}
              onChange={(e) => setSensorNoise(parseInt(e.target.value, 10))}
              className="w-full accent-indigo-500 cursor-pointer h-1.5 bg-slate-800 rounded-lg appearance-none"
              id="sensor-noise-slider"
            />
            <p className="text-[10px] text-slate-500 leading-relaxed">
              Inserts random jitter to simulate low-fidelity camera sensory feeds. Observe how the Kalman filter smoothing recovers highly accurate tracks from noisy inputs.
            </p>
          </div>
        </div>

        {/* Live Metrics Feed Card */}
        <div className="bg-slate-950 border border-slate-800 rounded-2xl p-6 shadow-xl space-y-4" id="live-diagnostics-card">
          <div className="flex items-center gap-2">
            <Eye className="w-5 h-5 text-emerald-400" />
            <h3 className="font-sans font-medium text-base text-slate-200">Diagnostics Hub</h3>
          </div>
          <div className="grid grid-cols-2 gap-4 text-xs font-mono" id="metrics-grid">
            <div className="bg-slate-900 border border-slate-800/60 p-3 rounded-xl">
              <div className="text-slate-500 text-[10px]">TOTAL TRACKS</div>
              <div className="text-xl font-bold text-slate-200 mt-1">{nextTrackId - 1}</div>
            </div>
            <div className="bg-slate-900 border border-slate-800/60 p-3 rounded-xl">
              <div className="text-slate-500 text-[10px]">TENTATIVE STATE</div>
              <div className="text-xl font-bold text-amber-400 mt-1">
                {tracks.filter((t) => t.status === 'tentative').length}
              </div>
            </div>
            <div className="bg-slate-900 border border-slate-800/60 p-3 rounded-xl col-span-2">
              <div className="text-slate-500 text-[10px] mb-1.5">CURRENT COHERENCY SPEED</div>
              <div className="flex items-center gap-2">
                <div className="flex-1 bg-slate-950 h-2 rounded overflow-hidden">
                  <div
                    className="bg-emerald-500 h-full transition-all duration-300"
                    style={{
                      width: `${Math.min(
                        100,
                        (tracks.filter((t) => t.status === 'active').length / (simObjects.length || 1)) * 100
                      )}%`,
                    }}
                  />
                </div>
                <div className="text-slate-300 text-xs">
                  {simObjects.length > 0
                    ? `${Math.round(
                        (tracks.filter((t) => t.status === 'active').length / simObjects.length) * 100
                      )}%`
                    : '100%'}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
