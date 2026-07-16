import React, { useState } from 'react';
import { Copy, Check, Download, FileCode, FileText, CheckCircle } from 'lucide-react';
import { sortPyCode, mainPyCode, requirementsTxt, readmeMd } from '../data/pythonCode';

interface FileTab {
  name: string;
  code: string;
  language: string;
  filename: string;
  description: string;
}

export default function CodeWorkspace() {
  const files: FileTab[] = [
    {
      name: 'sort.py',
      code: sortPyCode,
      language: 'python',
      filename: 'sort.py',
      description: 'Self-contained custom NumPy/SciPy implementation of the SORT Tracker featuring Kalman Box tracking and Hungarian optimal associations.',
    },
    {
      name: 'main.py',
      code: mainPyCode,
      language: 'python',
      filename: 'main.py',
      description: 'Real-time multi-threaded OpenCV streaming pipeline integrating pre-trained YOLOv8/v11, downscaling, frame-skipping optimizations, and visual overlays.',
    },
    {
      name: 'requirements.txt',
      code: requirementsTxt,
      language: 'text',
      filename: 'requirements.txt',
      description: 'Standard Python PIP dependency configurations for YOLO, SORT, OpenCV, NumPy, and SciPy.',
    },
    {
      name: 'README.md',
      code: readmeMd,
      language: 'markdown',
      filename: 'README.md',
      description: 'Complete project instruction handbook, covering mathematical formulations, state tracking configurations, and quick start guides.',
    },
  ];

  const [activeTabIdx, setActiveTabIdx] = useState<number>(0);
  const [copied, setCopied] = useState<boolean>(false);

  const activeFile = files[activeTabIdx];

  const handleCopy = () => {
    navigator.clipboard.writeText(activeFile.code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    const element = document.createElement('a');
    const file = new Blob([activeFile.code], { type: 'text/plain;charset=utf-8' });
    element.href = URL.createObjectURL(file);
    element.download = activeFile.filename;
    document.body.appendChild(element);
    element.click();
    document.body.removeChild(element);
  };

  return (
    <div className="space-y-6 max-w-5xl mx-auto" id="code-workspace-container">
      {/* File Selector Headers */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 bg-slate-900 border border-slate-800 rounded-xl p-4 shadow-lg" id="workspace-controls">
        <div className="flex flex-wrap gap-2">
          {files.map((file, idx) => (
            <button
              key={file.name}
              onClick={() => {
                setActiveTabIdx(idx);
                setCopied(false);
              }}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm transition-all duration-200 ${
                activeTabIdx === idx
                  ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/10 border border-indigo-500'
                  : 'bg-slate-950 text-slate-400 hover:text-slate-200 border border-slate-800 hover:border-slate-700'
              }`}
              id={`tab-button-${file.name}`}
            >
              {file.name.endsWith('.py') ? (
                <FileCode className="w-4 h-4" />
              ) : (
                <FileText className="w-4 h-4" />
              )}
              {file.name}
            </button>
          ))}
        </div>

        <div className="flex gap-2" id="action-buttons">
          <button
            onClick={handleCopy}
            className="flex items-center gap-2 px-3 py-1.5 text-xs font-medium text-slate-300 bg-slate-950 border border-slate-800 rounded-lg hover:bg-slate-900 hover:text-white transition duration-200"
            id="copy-btn"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-400" />
                <span className="text-emerald-400">Copied!</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                <span>Copy Code</span>
              </>
            )}
          </button>
          <button
            onClick={handleDownload}
            className="flex items-center gap-2 px-3 py-1.5 text-xs font-medium text-slate-300 bg-slate-950 border border-slate-800 rounded-lg hover:bg-slate-900 hover:text-white transition duration-200"
            id="download-btn"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Download File</span>
          </button>
        </div>
      </div>

      {/* Description and Info */}
      <div className="bg-indigo-950/20 border border-indigo-500/10 rounded-xl p-4 flex gap-3 items-start" id="file-description-box">
        <div className="p-1.5 bg-indigo-500/10 text-indigo-400 rounded-lg border border-indigo-500/20 mt-0.5">
          <CheckCircle className="w-4 h-4" />
        </div>
        <div>
          <h4 className="text-sm font-sans font-medium text-indigo-300 mb-1">
            File Description: {activeFile.filename}
          </h4>
          <p className="text-xs text-slate-400 leading-relaxed">
            {activeFile.description}
          </p>
        </div>
      </div>

      {/* Code Viewer */}
      <div className="bg-slate-950 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl relative" id="code-panel">
        {/* Terminal Header */}
        <div className="bg-slate-900 border-b border-slate-800 px-5 py-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 bg-red-500 rounded-full" />
            <span className="w-3 h-3 bg-yellow-500 rounded-full" />
            <span className="w-3 h-3 bg-emerald-500 rounded-full" />
            <span className="text-xs text-slate-400 font-mono ml-2">{activeFile.filename}</span>
          </div>
          <span className="text-xs text-slate-500 uppercase font-semibold font-mono">{activeFile.language}</span>
        </div>

        {/* Code Content */}
        <div className="overflow-x-auto max-h-[600px] overflow-y-auto" id="code-content-scroller">
          <pre className="p-5 font-mono text-xs sm:text-sm text-slate-300 leading-relaxed flex">
            {/* Line numbers column */}
            <div className="text-slate-600 select-none text-right pr-4 border-r border-slate-800/80 mr-4 min-w-[32px] hidden sm:block">
              {activeFile.code.split('\n').map((_, index) => (
                <div key={index}>{index + 1}</div>
              ))}
            </div>
            {/* Actual code column */}
            <code className="block flex-1 text-slate-300 select-all whitespace-pre">
              {activeFile.code}
            </code>
          </pre>
        </div>
      </div>
    </div>
  );
}
