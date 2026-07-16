import React, { useState } from 'react';
import { Activity, Code, BookOpen, Terminal, Cpu, CheckCircle } from 'lucide-react';
import SortSimulator from './components/SortSimulator';
import CodeWorkspace from './components/CodeWorkspace';
import MathGuide from './components/MathGuide';

export default function App() {
  const [activeTab, setActiveTab] = useState<'sim' | 'code' | 'theory'>('sim');

  return (
    <div className="min-h-screen bg-slate-950 font-sans text-slate-100 flex flex-col selection:bg-indigo-600/35 selection:text-indigo-200" id="app-root">
      {/* Decorative gradient blur in background */}
      <div className="fixed top-0 left-1/4 w-[500px] h-[500px] bg-indigo-600/10 rounded-full blur-[120px] pointer-events-none" />
      <div className="fixed bottom-0 right-1/4 w-[500px] h-[500px] bg-cyan-600/5 rounded-full blur-[120px] pointer-events-none" />

      {/* Main Top Header */}
      <header className="border-b border-slate-900 bg-slate-950/80 backdrop-blur-md sticky top-0 z-40" id="app-header">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-gradient-to-tr from-indigo-600 to-cyan-500 rounded-xl shadow-lg shadow-indigo-600/10 border border-indigo-500/30">
              <Cpu className="w-6 h-6 text-white animate-pulse" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg sm:text-xl font-sans font-semibold tracking-tight text-slate-100">
                  YOLO & SORT Tracking Studio
                </h1>
                <span className="hidden sm:inline-block px-2 py-0.5 bg-slate-900 border border-slate-800 text-slate-500 rounded text-[10px] font-mono">
                  v2.1
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Real-Time Multi-Object Detection and Kalman Filter SORT Tracking Environment
              </p>
            </div>
          </div>

          {/* Core Navigation Tabs */}
          <div className="flex bg-slate-950 border border-slate-900 p-1 rounded-xl self-start sm:self-auto" id="navigation-tabs">
            <button
              onClick={() => setActiveTab('sim')}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold tracking-wide uppercase transition-all duration-200 ${
                activeTab === 'sim'
                  ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/10'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/50'
              }`}
              id="tab-sim-btn"
            >
              <Activity className="w-3.5 h-3.5" />
              Live Simulator
            </button>
            <button
              onClick={() => setActiveTab('code')}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold tracking-wide uppercase transition-all duration-200 ${
                activeTab === 'code'
                  ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/10'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/50'
              }`}
              id="tab-code-btn"
            >
              <Code className="w-3.5 h-3.5" />
              Python Codebase
            </button>
            <button
              onClick={() => setActiveTab('theory')}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold tracking-wide uppercase transition-all duration-200 ${
                activeTab === 'theory'
                  ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/10'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/50'
              }`}
              id="tab-theory-btn"
            >
              <BookOpen className="w-3.5 h-3.5" />
              Theoretical Handbook
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl mx-auto w-full px-4 sm:px-6 lg:px-8 py-8 relative z-10" id="main-content">
        {activeTab === 'sim' && <SortSimulator />}
        {activeTab === 'code' && <CodeWorkspace />}
        {activeTab === 'theory' && <MathGuide />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-900 bg-slate-950/80 backdrop-blur-md py-6 mt-12 text-center text-xs text-slate-500" id="app-footer">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <p className="flex items-center justify-center sm:justify-start gap-1">
            <Terminal className="w-4 h-4 text-indigo-500" />
            Designed for real-time computer vision deployments.
          </p>
          <p className="text-slate-600">
            © 2026 Mandhati Sai Ganesh | Expert CV Workspace
          </p>
        </div>
      </footer>
    </div>
  );
}
