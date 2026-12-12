import React, { useState, useRef, useEffect } from 'react';
import { 
  ZoomIn, 
  ZoomOut, 
  RotateCcw, 
  Eye, 
  EyeOff, 
  Sliders, 
  Download
} from 'lucide-react';
import { AnalysisResultData } from '../../types';
import { SatQueryApiService } from '../../services/apiService';

interface EvidenceViewerProps {
  result: AnalysisResultData;
}

export const EvidenceViewer: React.FC<EvidenceViewerProps> = ({ result }) => {
  const [zoom, setZoom] = useState(1);
  const [splitPos, setSplitPos] = useState(50);
  const [isDragging, setIsDragging] = useState(false);
  const [viewMode, setViewMode] = useState<
    'split' | 'side-by-side' | 'mask-overlay' | 'difference-heatmap' | 'mosaic'
  >('split');
  const [maskVisible, setMaskVisible] = useState(true);
  const [maskOpacity, setMaskOpacity] = useState(80);
  const [containerWidth, setContainerWidth] = useState<number>(800);
  const containerRef = useRef<HTMLDivElement>(null);

  const evidence = result.evidence;
  const isChangeComparison = evidence.type === 'change_detection';
  const comparisonUnavailable = isChangeComparison && evidence.comparisonAvailable === false;
  const hasMosaic = Boolean(evidence.mosaic?.visual);
  const hasLandmarkBoxes = Boolean(evidence.boundingBoxes && evidence.boundingBoxes.length > 0);

  useEffect(() => {
    if (comparisonUnavailable) {
      setViewMode(hasMosaic ? 'mosaic' : 'side-by-side');
      setMaskVisible(hasLandmarkBoxes);
    }
  }, [comparisonUnavailable, hasMosaic, hasLandmarkBoxes]);

  useEffect(() => {
    if (!containerRef.current) return;
    const updateWidth = () => {
      if (containerRef.current) {
        setContainerWidth(containerRef.current.clientWidth);
      }
    };
    updateWidth();
    window.addEventListener('resize', updateWidth);
    return () => window.removeEventListener('resize', updateWidth);
  }, []);

  const getVisualBackground = (visual?: string, fallback: string = 'linear-gradient(135deg, #0f172a, #1e293b)') => {
    if (!visual) return fallback;
    const resolved = visual.startsWith('/api/') ? SatQueryApiService.getFullUrl(visual) : visual;
    if (resolved.startsWith('http') || resolved.startsWith('/') || resolved.startsWith('data:')) {
      return `url("${resolved}") center/cover no-repeat`;
    }
    return resolved;
  };

  const getFullArtifactUrl = (url?: string) => {
    if (!url) return '#';
    if (url.startsWith('http://') || url.startsWith('https://')) return url;
    return SatQueryApiService.getFullUrl(url);
  };


  const handlePointerDown = (e: React.PointerEvent) => {
    if (comparisonUnavailable || viewMode !== 'split') return;
    setIsDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!isDragging || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = Math.max(5, Math.min(rect.width - 5, e.clientX - rect.left));
    const percent = (x / rect.width) * 100;
    setSplitPos(Math.round(percent));
  };

  const handlePointerUp = (e: React.PointerEvent) => {
    setIsDragging(false);
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // safe fallback
    }
  };

  return (
    <div className="space-y-4">
      {/* Evidence Viewer Controls Bar */}
      <div className="p-3 rounded-xl bg-white border border-slate-200 flex flex-wrap items-center justify-between gap-3 text-xs">
        {/* Comparison Mode Switcher */}
        <div className="flex items-center gap-1.5 p-1 rounded-lg bg-slate-100 border border-slate-200">
          <button
            onClick={() => setViewMode('split')}
            disabled={comparisonUnavailable}
            title={comparisonUnavailable ? 'Split view requires a reliable image alignment.' : undefined}
            className={`px-3 py-1 rounded-md transition-all ${
              comparisonUnavailable ? 'text-slate-300 cursor-not-allowed' : 'cursor-pointer'
            } ${
              viewMode === 'split'
                ? 'bg-blue-600 text-white font-bold shadow-xs'
                : comparisonUnavailable ? '' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Split Slider
          </button>
          <button
            onClick={() => setViewMode('side-by-side')}
            className={`px-3 py-1 rounded-md transition-all cursor-pointer ${
              viewMode === 'side-by-side'
                ? 'bg-blue-600 text-white font-bold shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Side-by-Side
          </button>
          <button
            onClick={() => setViewMode('mask-overlay')}
            disabled={comparisonUnavailable}
            title={comparisonUnavailable ? 'No change mask was produced because alignment failed.' : undefined}
            className={`px-3 py-1 rounded-md transition-all ${
              comparisonUnavailable ? 'text-slate-300 cursor-not-allowed' : 'cursor-pointer'
            } ${
              viewMode === 'mask-overlay'
                ? 'bg-blue-600 text-white font-bold shadow-xs'
                : comparisonUnavailable ? '' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Mask Overlay
          </button>
          {hasMosaic && (
            <button
              onClick={() => setViewMode('mosaic')}
              className={`px-3 py-1 rounded-md transition-all cursor-pointer ${
                viewMode === 'mosaic'
                  ? 'bg-blue-600 text-white font-bold shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Stitched Mosaic
            </button>
          )}
          {isChangeComparison && (
            <button
              onClick={() => setViewMode('difference-heatmap')}
              disabled={comparisonUnavailable || !evidence.heatmap?.visual}
              title={
                comparisonUnavailable
                  ? 'No heatmap was produced because alignment failed.'
                  : evidence.heatmap?.visual
                    ? 'Show candidate image-value differences.'
                    : 'No difference heatmap is available.'
              }
              className={`px-3 py-1 rounded-md transition-all ${
                comparisonUnavailable || !evidence.heatmap?.visual
                  ? 'text-slate-300 cursor-not-allowed'
                  : 'cursor-pointer'
              } ${
                viewMode === 'difference-heatmap'
                  ? 'bg-blue-600 text-white font-bold shadow-xs'
                  : comparisonUnavailable || !evidence.heatmap?.visual
                    ? ''
                    : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Difference Heatmap
            </button>
          )}
        </div>

        {/* Zoom & Layer Toggles */}
        <div className="flex items-center gap-2">
          {/* Zoom Buttons */}
          <div className="flex items-center gap-1 p-1 rounded-lg bg-slate-100 border border-slate-200">
            <button
              onClick={() => setZoom(prev => Math.min(3, Number((prev + 0.25).toFixed(2))))}
              className="p-1.5 rounded text-slate-600 hover:text-slate-900 cursor-pointer"
              title="Zoom In"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <span className="px-1.5 text-[11px] font-bold text-slate-700">
              {Math.round(zoom * 100)}%
            </span>
            <button
              onClick={() => setZoom(prev => Math.max(0.5, Number((prev - 0.25).toFixed(2))))}
              className="p-1.5 rounded text-slate-600 hover:text-slate-900 cursor-pointer"
              title="Zoom Out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setZoom(1)}
              className="p-1.5 rounded text-slate-600 hover:text-slate-900 cursor-pointer"
              title="Reset Zoom"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Mask Visibility Toggle */}
          <button
            onClick={() => setMaskVisible(!maskVisible)}
            disabled={!hasLandmarkBoxes && comparisonUnavailable}
            title={
              comparisonUnavailable && !hasLandmarkBoxes
                ? 'No candidate mask is available.'
                : 'Show highlighted regions'
            }
            className={`px-2.5 py-1.5 rounded-lg border flex items-center gap-1.5 transition-all ${
              !hasLandmarkBoxes && comparisonUnavailable ? 'cursor-not-allowed bg-slate-50 border-slate-200 text-slate-300' : 'cursor-pointer'
            } ${
              maskVisible
                ? 'bg-blue-50 border-blue-300 text-blue-700 font-bold'
                : !hasLandmarkBoxes && comparisonUnavailable ? '' : 'bg-slate-100 border-slate-200 text-slate-400'
            }`}
          >
            {maskVisible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span>{comparisonUnavailable ? 'Highlight Regions' : 'Highlight Mask'}</span>
          </button>
        </div>
      </div>

      {comparisonUnavailable && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-950">
          <strong>{evidence.reliability?.adjacentTiles ? 'Neighboring tiles, not a time pair: ' : 'Comparison not run: '}</strong>
          {evidence.comparisonStatus || 'The images could not be aligned reliably.'}
          <span className="block mt-1 text-xs text-amber-800">
            {hasMosaic
              ? 'The stitched mosaic shows how the two frames join. Split and difference views stay off so unaligned pixels are not treated as the same place.'
              : 'View the original images side by side. Split and mask views are disabled to avoid implying that unaligned pixels represent the same place.'}
          </span>
        </div>
      )}

      {evidence.reliability && (
        <div className="rounded-xl border border-slate-200 bg-white px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-400 font-bold">Analysis reliability</div>
              <div className="text-sm font-bold text-slate-900">{evidence.reliability.label || 'Assessment recorded'}</div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {(evidence.imageA?.date || evidence.imageB?.date) && (
                <span className="px-2.5 py-1 rounded-full text-[11px] font-semibold bg-slate-100 text-slate-700 border border-slate-200">
                  Timeline: {evidence.imageA?.date || 'Image 1'} → {evidence.imageB?.date || 'Image 2'}
                </span>
              )}
              {evidence.vlmVisualUnderstanding?.used && evidence.vlmVisualUnderstanding.model && (
                <span className="px-2.5 py-1 rounded-full text-[11px] font-semibold bg-blue-50 text-blue-700 border border-blue-200">
                  Visual AI: {evidence.vlmVisualUnderstanding.model}
                </span>
              )}
              <span className={`px-2.5 py-1 rounded-full text-[11px] font-bold border ${
                evidence.reliability.spatialAligned
                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                  : 'bg-amber-50 text-amber-900 border-amber-200'
              }`}>
                {evidence.reliability.spatialAligned ? 'Images aligned' : 'Same-place alignment not confirmed'}
              </span>
            </div>
          </div>
          {evidence.reliability.checks && evidence.reliability.checks.length > 0 && (
            <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-2">
              {evidence.reliability.checks.map((check) => (
                <div key={check.name} className="rounded-lg bg-slate-50 border border-slate-200 px-3 py-2">
                  <div className="text-[11px] font-bold text-slate-700">{check.name}</div>
                  <div className="text-[11px] text-slate-600 mt-0.5">{check.detail}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* VIEWPORT CANVAS (Depending on Task Type & viewMode) */}
      <div className="relative rounded-2xl bg-slate-950 border border-slate-800 overflow-hidden shadow-2xl">
        {/* SPLIT SLIDER VIEW */}
        {viewMode === 'split' && (
          <div
            ref={containerRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            className="relative h-[420px] sm:h-[480px] w-full select-none overflow-hidden cursor-ew-resize group"
          >
            {/* Background Layer: After / Result Image */}
            <div
              className="absolute inset-0 w-full h-full transition-transform duration-75"
              style={{
                transform: `scale(${zoom})`,
                transformOrigin: 'center center',
                background: getVisualBackground(
                  evidence.changeMap?.visual ||
                  result.urls?.overlay_url ||
                  result.urls?.mask_url ||
                  result.urls?.heatmap_url ||
                  evidence.fusedResult?.visual ||
                  evidence.imageB?.visual ||
                  evidence.imageA?.visual
                )
              }}
            >
              <div className="absolute inset-0 geo-grid-pattern opacity-40" />

              {/* Bounding Boxes if Grounding */}
              {maskVisible && evidence.boundingBoxes && (
                <div className="absolute inset-0 pointer-events-none p-8 flex items-center justify-center">
                  {evidence.boundingBoxes.map(bb => (
                    <div
                      key={bb.id}
                      style={{
                        position: 'absolute',
                        left: `${bb.x}%`,
                        top: `${bb.y}%`,
                        width: `${bb.width}%`,
                        height: `${bb.height}%`,
                        borderColor: bb.color,
                        borderWidth: '2px',
                        borderStyle: 'solid',
                        backgroundColor: `${bb.color}22`
                      }}
                      className="rounded-lg transition-all pointer-events-auto group/box"
                    >
                      <span
                        style={{ backgroundColor: bb.color }}
                        className="absolute -top-6 left-0 px-2 py-0.5 rounded text-[10px] font-bold text-slate-950 font-mono shadow-md"
                      >
                        {bb.label}
                        {result.confidenceLevel !== 'Preliminary' ? ` (score ${bb.confidence}%)` : ''}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {/* Right Tag Label */}
              <div className="absolute bottom-4 right-4 z-20 px-3 py-1.5 rounded-lg bg-slate-900/90 border border-cyan-500/40 text-cyan-300 font-mono text-xs shadow-lg backdrop-blur-sm pointer-events-none">
                <span className="font-bold">
                  {evidence.changeMap?.label || evidence.fusedResult?.label || evidence.imageB?.label || 'AI Analysis Output'}
                </span>
              </div>
            </div>

            {/* Foreground Layer: Baseline / Raw Image */}
            <div
              className="absolute inset-0 h-full overflow-hidden pointer-events-none transition-transform duration-75"
              style={{
                width: `${splitPos}%`,
                transform: `scale(${zoom})`,
                transformOrigin: 'left center'
              }}
            >
              <div
                className="absolute inset-0 h-full"
                style={{
                  width: `${containerWidth}px`,
                  background: getVisualBackground(evidence.imageA?.visual, 'linear-gradient(135deg, #1e293b 0%, #334155 50%, #475569 100%)')
                }}
              >
                <div className="absolute inset-0 geo-grid-pattern opacity-30" />

                <div className="absolute bottom-4 left-4 z-20 px-3 py-1.5 rounded-lg bg-slate-950/90 border border-slate-700 text-slate-300 font-mono text-xs shadow-lg backdrop-blur-sm">
                  <span className="font-bold">
                    {evidence.imageA?.label || 'Baseline Raw Imagery'}
                  </span>
                </div>
              </div>
            </div>

            {/* Draggable Divider Handle */}
            <div
              className="absolute top-0 bottom-0 w-1 bg-blue-600 z-30 shadow-sm"
              style={{ left: `${splitPos}%` }}
            >
              <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-8 rounded-full bg-blue-600 text-white border-2 border-white shadow-md flex items-center justify-center cursor-ew-resize hover:scale-110 active:scale-95 transition-transform">
                <Sliders className="w-4 h-4 rotate-90" />
              </div>
            </div>

            {/* Top Chip */}
            <div className="absolute top-4 left-1/2 -translate-x-1/2 z-20 px-3 py-1 rounded-full bg-slate-950/80 border border-slate-700 text-[11px] text-slate-300 backdrop-blur-sm pointer-events-none flex items-center gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-blue-500" />
              <span>Split: {splitPos}% / {100 - splitPos}%</span>
              <span>•</span>
              <span>Zoom: {Math.round(zoom * 100)}%</span>
            </div>
          </div>
        )}

        {/* SIDE-BY-SIDE VIEW */}
        {viewMode === 'side-by-side' && (
          <div className="p-4 grid grid-cols-1 md:grid-cols-2 gap-4 h-[420px] sm:h-[480px]">
            {/* Left Image */}
            <div
              className="h-full rounded-xl relative overflow-hidden border border-slate-700 flex flex-col justify-between p-4"
              style={{ background: getVisualBackground(evidence.imageA?.visual, 'linear-gradient(135deg, #1e293b, #334155)') }}
            >
              <div className="absolute inset-0 geo-grid-pattern opacity-30 pointer-events-none" />
              {maskVisible && evidence.boundingBoxes && (
                <div className="absolute inset-0 pointer-events-none p-4">
                  {evidence.boundingBoxes.filter(bb => !bb.source || bb.source === 'imageA').map(bb => (
                    <div
                      key={bb.id}
                      style={{
                        position: 'absolute',
                        left: `${bb.x}%`,
                        top: `${bb.y}%`,
                        width: `${bb.width}%`,
                        height: `${bb.height}%`,
                        borderColor: bb.color,
                        borderWidth: '2px',
                        borderStyle: 'solid',
                        backgroundColor: `${bb.color}22`
                      }}
                      className="rounded-lg"
                    >
                      <span
                        style={{ backgroundColor: bb.color }}
                        className="absolute -top-5 left-0 px-2 py-0.5 rounded text-[10px] font-bold text-white font-mono shadow-md whitespace-nowrap"
                      >
                        {bb.label}
                      </span>
                    </div>
                  ))}
                </div>
              )}
              <span className="relative z-10 px-2.5 py-1 rounded bg-slate-950/80 text-xs text-slate-300 self-start">
                {evidence.imageA?.label || 'Input Image A'}
              </span>
              <span className="relative z-10 text-[11px] text-slate-400">
                {evidence.imageA?.date
                  ? `Capture date: ${evidence.imageA.date}`
                  : 'Capture date not recorded'}
              </span>
            </div>

            {/* Right Image */}
            <div
              className="h-full rounded-xl relative overflow-hidden border border-blue-300 flex flex-col justify-between p-4"
              style={{
                background: getVisualBackground(
                  (comparisonUnavailable ? evidence.imageB?.visual : evidence.changeMap?.visual) ||
                  result.urls?.overlay_url ||
                  result.urls?.mask_url ||
                  result.urls?.heatmap_url ||
                  evidence.fusedResult?.visual ||
                  evidence.imageB?.visual ||
                  evidence.imageA?.visual,
                  'linear-gradient(135deg, #0f172a, #0369a1)'
                )
              }}
            >
              <div className="absolute inset-0 geo-grid-pattern opacity-30 pointer-events-none" />

              {/* Bounding Boxes in Side-by-Side View */}
              {maskVisible && evidence.boundingBoxes && (
                <div className="absolute inset-0 pointer-events-none p-4 sm:p-6 flex items-center justify-center">
                  {evidence.boundingBoxes.filter(bb => !bb.source || bb.source === 'imageB' || !comparisonUnavailable).map(bb => (
                    <div
                      key={bb.id}
                      style={{
                        position: 'absolute',
                        left: `${bb.x}%`,
                        top: `${bb.y}%`,
                        width: `${bb.width}%`,
                        height: `${bb.height}%`,
                        borderColor: bb.color,
                        borderWidth: '2px',
                        borderStyle: 'solid',
                        backgroundColor: `${bb.color}25`
                      }}
                      className="rounded-lg transition-all pointer-events-auto group/box"
                    >
                      <span
                        style={{ backgroundColor: bb.color }}
                        className="absolute -top-5 left-0 px-2 py-0.5 rounded text-[10px] font-bold text-slate-950 font-mono shadow-md whitespace-nowrap"
                      >
                        {bb.label} {bb.confidence && !bb.label.includes('%') ? `(score ${bb.confidence}%)` : ''}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              <span className="relative z-10 px-2.5 py-1 rounded bg-blue-50 border border-blue-200 text-xs text-blue-700 font-bold self-start">
                {evidence.changeMap?.label || evidence.fusedResult?.label || evidence.imageB?.label || (result.urls?.overlay_url ? 'AI Detection Overlay' : 'Evidence Mask')}
              </span>
              <span className="relative z-10 text-[11px] text-blue-600 font-semibold">
                {comparisonUnavailable
                  ? evidence.imageB?.date
                    ? `Capture date: ${evidence.imageB.date}`
                    : 'Capture date not recorded'
                  : result.confidenceLevel === 'Preliminary'
                    ? 'Preliminary band-based estimate; no trained model weights'
                    : `Model score: ${result.confidence}% (not certainty)`}
              </span>
            </div>
          </div>
        )}

        {/* MASK OVERLAY VIEW */}
        {viewMode === 'mask-overlay' && (
          <div
            className="relative h-[420px] sm:h-[480px] w-full overflow-hidden p-6 flex flex-col justify-between"
            style={{ background: getVisualBackground(evidence.imageA?.visual, 'linear-gradient(135deg, #1e293b, #334155)') }}
          >
            <div className="absolute inset-0 geo-grid-pattern opacity-30 pointer-events-none" />

            {/* Overlay Mask */}
            {maskVisible && (
              <div
                className="absolute inset-0 pointer-events-none transition-opacity duration-200"
                style={{
                  background: getVisualBackground(
                    evidence.changeMap?.visual ||
                    result.urls?.overlay_url ||
                    result.urls?.mask_url ||
                    result.urls?.heatmap_url ||
                    evidence.fusedResult?.visual,
                    'linear-gradient(135deg, rgba(37,99,235,0.3), rgba(245,158,11,0.3))'
                  ),
                  opacity: maskOpacity / 100
                }}
              />
            )}

            <div className="relative z-10 flex items-center justify-between">
              <span className="px-2.5 py-1 rounded bg-slate-950/80 text-xs text-slate-300">
                Overlay Mode
              </span>

              {/* Opacity slider */}
              <div className="flex items-center gap-2 px-3 py-1 rounded-lg bg-slate-950/90 border border-slate-700 text-xs text-slate-300">
                <span>Opacity: {maskOpacity}%</span>
                <input
                  type="range"
                  min="10"
                  max="100"
                  value={maskOpacity}
                  onChange={(e) => setMaskOpacity(Number(e.target.value))}
                  className="w-20 accent-blue-600"
                />
              </div>
            </div>

            <div className="relative z-10 p-3 rounded-xl bg-slate-950/90 border border-slate-700 text-xs text-slate-300">
              {evidence.changeMap?.legend || 'AI Detection Mask displayed over satellite imagery'}
            </div>
          </div>
        )}

        {viewMode === 'mosaic' && evidence.mosaic?.visual && (
          <div
            className="relative h-[420px] sm:h-[480px] w-full overflow-hidden p-6 flex flex-col justify-between"
            style={{
              background: getVisualBackground(
                evidence.mosaic.visual,
                'linear-gradient(135deg, #1e293b, #334155)'
              )
            }}
          >
            <div className="absolute inset-0 geo-grid-pattern opacity-20 pointer-events-none" />
            <div className="relative z-10 self-start px-3 py-1.5 rounded-lg bg-slate-950/90 border border-slate-700 text-xs text-white">
              {evidence.mosaic.label}
            </div>
            <div className="relative z-10 self-start max-w-xl p-3 rounded-xl bg-slate-950/90 border border-slate-700 text-xs text-slate-200">
              {evidence.mosaic.legend}
            </div>
          </div>
        )}

        {viewMode === 'difference-heatmap' && (
          <div
            className="relative h-[420px] sm:h-[480px] w-full overflow-hidden p-6 flex flex-col justify-between"
            style={{
              background: getVisualBackground(
                evidence.heatmap?.visual,
                'linear-gradient(135deg, #1e293b, #334155)'
              )
            }}
          >
            <div className="absolute inset-0 geo-grid-pattern opacity-20 pointer-events-none" />
            <div className="relative z-10 self-start px-3 py-1.5 rounded-lg bg-slate-950/90 border border-slate-700 text-xs text-white">
              {evidence.heatmap?.label || 'Candidate Difference Heatmap'}
            </div>
            <div className="relative z-10 self-start max-w-xl p-3 rounded-xl bg-slate-950/90 border border-slate-700 text-xs text-slate-200">
              {evidence.heatmap?.legend || 'Image-value differences are candidates, not confirmed land-cover changes.'}
            </div>
          </div>
        )}
      </div>

      {evidence.appearanceComparison && !evidence.appearanceComparison.classificationReliable && (
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-[10px] uppercase tracking-wider text-slate-400 font-bold">Visible color mix</div>
          <p className="text-xs text-slate-500 mt-1 mb-3">
            These bars describe how much of each photo looks dark green, bright green, or tan. They are not land-cover classes.
          </p>
          {(['image1', 'image2'] as const).map((key, idx) => {
            const tones = evidence.appearanceComparison?.[key];
            if (!tones) return null;
            const rows = [
              { label: 'Dark green', value: tones.dark_green || 0, color: '#166534' },
              { label: 'Bright green', value: tones.bright_green || 0, color: '#16a34a' },
              { label: 'Tan / brown', value: tones.tan_brown || 0, color: '#b45309' }
            ];
            return (
              <div key={key} className="mb-3 last:mb-0">
                <div className="text-xs font-bold text-slate-800 mb-1.5">{idx === 0 ? 'Image 1' : 'Image 2'}</div>
                <div className="space-y-1.5">
                  {rows.map(row => (
                    <div key={row.label} className="flex items-center gap-2 text-[11px]">
                      <span className="w-24 text-slate-500">{row.label}</span>
                      <div className="flex-1 h-2 rounded-full bg-slate-100 overflow-hidden">
                        <div className="h-full rounded-full" style={{ width: `${Math.min(100, row.value)}%`, backgroundColor: row.color }} />
                      </div>
                      <span className="w-10 text-right font-semibold text-slate-700">{row.value.toFixed(0)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {evidence.changeInsights && evidence.changeInsights.length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {evidence.changeInsights.map((insight, idx) => (
            <div key={`${insight.category}-${idx}`} className="rounded-xl border border-slate-200 bg-white p-3.5 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <div className="text-xs font-bold text-slate-900">{insight.title}</div>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-blue-50 text-blue-700 border border-blue-200 shrink-0">
                  {insight.status}
                </span>
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed">{insight.summary}</p>
            </div>
          ))}
        </div>
      )}

      {evidence.comparisonRegions && evidence.comparisonRegions.length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-slate-400 font-bold">Region-by-region notes</div>
            <p className="text-xs text-slate-500 mt-1">
              {comparisonUnavailable
                ? 'Each card compares the same screen position in the two uploads.'
                : 'Each card describes a sector of the aligned comparison.'}
            </p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {evidence.comparisonRegions.map((region) => (
              <div key={region.id || region.position} className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-2">
                <div className="text-xs font-bold text-slate-900">{region.position}</div>
                {(region.image1_crop || region.image2_crop) && (
                  <div className="grid grid-cols-2 gap-2">
                    {region.image1_crop && (
                      <div className="space-y-1">
                        <div className="text-[10px] font-semibold text-slate-500">Image 1 crop</div>
                        <img src={region.image1_crop} alt={`${region.position} Image 1`} className="w-full h-20 object-cover rounded border border-slate-200" />
                      </div>
                    )}
                    {region.image2_crop && (
                      <div className="space-y-1">
                        <div className="text-[10px] font-semibold text-slate-500">Image 2 crop</div>
                        <img src={region.image2_crop} alt={`${region.position} Image 2`} className="w-full h-20 object-cover rounded border border-slate-200" />
                      </div>
                    )}
                  </div>
                )}
                <p className="text-[11px] text-slate-600"><span className="font-semibold text-slate-800">Image 1:</span> {region.image1_observation}</p>
                <p className="text-[11px] text-slate-600"><span className="font-semibold text-slate-800">Image 2:</span> {region.image2_observation}</p>
                <p className="text-[11px] text-slate-700">{region.visible_difference}</p>
                {region.possible_interpretation && (
                  <p className="text-[11px] text-blue-800 bg-blue-50/70 border border-blue-100 rounded px-2 py-1">
                    <span className="font-semibold">Interpretation:</span> {region.possible_interpretation}
                  </p>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Quantitative Findings Stats Row */}
      {evidence.stats && evidence.stats.length > 0 && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {evidence.stats.map((st, i) => (
            <div
              key={i}
              className="p-3 rounded-xl bg-white border border-slate-200 text-xs"
            >
              <div className="text-[10px] uppercase text-slate-400 font-semibold">{st.label}</div>
              <div className="text-base font-extrabold text-slate-900 mt-0.5">
                {st.value}
              </div>
              {st.delta && (
                <div className="text-[10px] text-blue-600 font-semibold mt-0.5">
                  {st.delta}
                </div>
              )}
              {typeof st.ratio === 'number' && (
                <div
                  className="mt-2 h-1.5 rounded-full bg-slate-100 overflow-hidden"
                  role="img"
                  aria-label={`${st.label}: ${Math.round(st.ratio)} percent`}
                >
                  <div
                    className="h-full rounded-full bg-blue-500"
                    style={{ width: `${Math.max(0, Math.min(100, st.ratio))}%` }}
                  />
                </div>
              )}
            </div>
          ))}
        </div>
      )}

    </div>
  );
};
