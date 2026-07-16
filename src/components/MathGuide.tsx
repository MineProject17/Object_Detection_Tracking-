import React from 'react';
import { BookOpen, Percent, BrainCircuit, Activity, Sliders, Cpu } from 'lucide-react';

export default function MathGuide() {
  return (
    <div className="space-y-8 max-w-5xl mx-auto text-slate-100" id="math-guide">
      {/* Overview Card */}
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 sm:p-8 shadow-xl relative overflow-hidden" id="math-overview">
        <div className="absolute top-0 right-0 w-96 h-96 bg-cyan-500/5 rounded-full blur-3xl" />
        <div className="relative">
          <div className="inline-flex items-center gap-2 bg-cyan-500/10 text-cyan-400 px-3 py-1.5 rounded-full text-xs font-semibold mb-4 border border-cyan-500/20">
            <BookOpen className="w-3.5 h-3.5" />
            Theoretical Framework
          </div>
          <h2 className="text-2xl sm:text-3xl font-sans font-medium text-slate-100 tracking-tight mb-3">
            Demystifying SORT Tracking
          </h2>
          <p className="text-slate-400 text-sm sm:text-base leading-relaxed">
            Simple Online and Realtime Tracking (SORT) is a highly efficient framework designed for 2D multi-object tracking.
            By combining deep learning object detections (YOLO) with lightweight classical estimators (Kalman Filter) and
            graph theory (Hungarian Algorithm), SORT achieves state-of-the-art speeds with remarkable tracking precision.
          </p>
        </div>
      </div>

      {/* Grid of Components */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6" id="math-grid">
        {/* Kalman State Space */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-md hover:border-slate-700 transition duration-300" id="kalman-math">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2.5 bg-indigo-500/10 text-indigo-400 rounded-lg border border-indigo-500/20">
              <BrainCircuit className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-sans font-medium text-slate-200">1. Kalman State Representation</h3>
              <p className="text-xs text-slate-400">Trajectory Estimation & Noise Recovery</p>
            </div>
          </div>
          <p className="text-xs sm:text-sm text-slate-400 mb-4 leading-relaxed">
            Each tracked object is modeled as a linear dynamic system. The system state is defined by a 7-dimensional vector representing position, area (scale), aspect ratio, and their temporal derivatives:
          </p>
          <div className="bg-slate-950/80 rounded-lg p-4 font-mono text-xs sm:text-sm text-indigo-300 border border-slate-800 text-center mb-4">
            x = [u, v, s, r, u̇, v̇, ṡ]ᵀ
          </div>
          <ul className="space-y-2 text-xs text-slate-400">
            <li>• <strong className="text-slate-300 font-medium">u, v:</strong> Bounding box center coordinate pixels.</li>
            <li>• <strong className="text-slate-300 font-medium">s:</strong> Scale of bounding box (pixel area: width × height).</li>
            <li>• <strong className="text-slate-300 font-medium">r:</strong> Aspect ratio of box width to height (w/h).</li>
            <li>• <strong className="text-slate-300 font-medium">u̇, v̇, ṡ:</strong> Velocities representing coordinates and scale rates of change.</li>
          </ul>
        </div>

        {/* Intersection-Over-Union */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-md hover:border-slate-700 transition duration-300" id="iou-math">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2.5 bg-emerald-500/10 text-emerald-400 rounded-lg border border-emerald-500/20">
              <Percent className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-sans font-medium text-slate-200">2. Intersection-Over-Union (IoU)</h3>
              <p className="text-xs text-slate-400">Overlap Similarity Metric</p>
            </div>
          </div>
          <p className="text-xs sm:text-sm text-slate-400 mb-4 leading-relaxed">
            IoU measures the spatial overlap accuracy between an incoming raw detection bounding box and a predicted Kalman state box to establish target identity similarity:
          </p>
          <div className="bg-slate-950/80 rounded-lg p-3 font-mono text-xs sm:text-sm text-emerald-300 border border-slate-800 text-center mb-4">
            IoU(A, B) = Area(A ∩ B) / Area(A ∪ B)
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Where <code className="text-slate-300">A ∩ B</code> represents the overlapping rectangle area, and <code className="text-slate-300">A ∪ B</code> represents the total combined area (Area_A + Area_B - Overlap). This bounds the value strictly between <code className="text-emerald-400 font-semibold">0.0 (no overlap)</code> and <code className="text-emerald-400 font-semibold">1.0 (perfect alignment)</code>.
          </p>
        </div>

        {/* Hungarian Bipartite Matching */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-md hover:border-slate-700 transition duration-300" id="hungarian-math">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2.5 bg-cyan-500/10 text-cyan-400 rounded-lg border border-cyan-500/20">
              <Activity className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-sans font-medium text-slate-200">3. Hungarian Bipartite Assignment</h3>
              <p className="text-xs text-slate-400">Solving the Bipartite Association Problem</p>
            </div>
          </div>
          <p className="text-xs sm:text-sm text-slate-400 mb-4 leading-relaxed">
            Given N detections and M active tracks, we populate an N × M cost matrix:
          </p>
          <div className="bg-slate-950/80 rounded-lg p-3 font-mono text-xs sm:text-sm text-cyan-300 border border-slate-800 text-center mb-4">
            Cost[i, j] = 1 - IoU(Det_i, Track_j)
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            The Hungarian (Kuhn-Munkres) algorithm computes the optimal global assignment that minimizes total overlap distance. If an assigned match's overlap is below <code className="text-slate-300">iou_threshold</code>, it is safely rejected, spawning a new independent track instead.
          </p>
        </div>

        {/* Track Lifecycles */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-md hover:border-slate-700 transition duration-300" id="lifecycle-math">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2.5 bg-amber-500/10 text-amber-400 rounded-lg border border-amber-500/20">
              <Sliders className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-sans font-medium text-slate-200">4. Tracker State Transitions</h3>
              <p className="text-xs text-slate-400">Track Lifetime Operations</p>
            </div>
          </div>
          <ul className="space-y-3.5 text-xs text-slate-400">
            <li className="flex gap-2">
              <span className="text-emerald-400 font-semibold min-w-[70px]">Tentative:</span>
              <span>New detections start here. A minimum sequence of consecutive matches (<code className="text-slate-300 font-semibold">min_hits</code>) is required before promoting to Active.</span>
            </li>
            <li className="flex gap-2">
              <span className="text-cyan-400 font-semibold min-w-[70px]">Active:</span>
              <span>Fully confirmed track shown on output display. Draws bounding boxes, trails, labels, and tracking IDs.</span>
            </li>
            <li className="flex gap-2">
              <span className="text-red-400 font-semibold min-w-[70px]">Lost/Dead:</span>
              <span>If an object is occluded, the Kalman state propagates predictions. If no update occurs within <code className="text-slate-300 font-semibold">max_age</code> frames, the track is permanently deleted.</span>
            </li>
          </ul>
        </div>
      </div>

      {/* Speed Optimization Principles */}
      <div className="bg-slate-900/50 border border-slate-800/80 rounded-xl p-6" id="optimization-guide">
        <h3 className="text-lg font-sans font-medium text-slate-200 flex items-center gap-2 mb-4">
          <Cpu className="w-5 h-5 text-indigo-400" />
          High-Speed Pipeline Optimization Principles
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-xs text-slate-400">
          <div className="space-y-1.5">
            <h4 className="font-semibold text-slate-300">Asynchronous Multi-Threading</h4>
            <p className="leading-relaxed">
              Decoupling camera decoding from GPU inference. A background thread continually fetches the latest frames, ensuring model inference never waits on disk/hardware bottlenecks.
            </p>
          </div>
          <div className="space-y-1.5">
            <h4 className="font-semibold text-slate-300">Resolution Downsampling</h4>
            <p className="leading-relaxed">
              Inference time scales with pixel volume. Downscaling frames to a unified width (e.g., 640px) speed-runs detection inference, scaling outcomes back to coordinate with full-resolution frames.
            </p>
          </div>
          <div className="space-y-1.5">
            <h4 className="font-semibold text-slate-300">Inference Frame Skipping</h4>
            <p className="leading-relaxed">
              YOLO model computation is heavy. By running object detection every N-th frame and relying on fast Kalman state transitions (x(t) = F * x(t-1)) on intermediate frames, frame rates surge up to 2-3x.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
