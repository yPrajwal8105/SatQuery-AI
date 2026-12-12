import React, { useState, useEffect } from 'react';
import { 
  Sparkles, 
  Compass, 
  ArrowRight, 
  FileText, 
  CheckCircle2, 
  RefreshCw, 
  AlertCircle,
  Share2,
  BookmarkPlus,
  Download
} from 'lucide-react';
import { ImageUploader } from './ImageUploader';
import { QueryBox } from './QueryBox';
import { AgentProcessingView } from './AgentProcessingView';
import { EvidenceViewer } from './EvidenceViewer';
import { ExecutionSummary } from './ExecutionSummary';
import { 
  ImageAnalysisMode, 
  UploadedImageMeta, 
  AnalysisResultData, 
  AgentProcessStep, 
  ReportItem 
} from '../../types';
import { AnalysisScenario, MOCK_SCENARIOS } from '../../data/mockData';
import { SatQueryApiService, AnalyzeResult } from '../../services/apiService';
import { PdfReportService } from '../../services/pdfReportService';

interface NewAnalysisWorkspaceProps {
  initialScenario?: AnalysisScenario;
  onSaveReport?: (report: ReportItem) => void;
  onViewReports?: () => void;
}

export const NewAnalysisWorkspace: React.FC<NewAnalysisWorkspaceProps> = ({
  initialScenario,
  onSaveReport,
  onViewReports
}) => {
  // Default to the first scenario (Urban Expansion Change VQA from Section 8 of design.md)
  const defaultScenario = initialScenario || MOCK_SCENARIOS[0];

  const [mode, setMode] = useState<ImageAnalysisMode>('single');
  const [images, setImages] = useState<UploadedImageMeta[]>([]);
  const [query, setQuery] = useState('');
  const [activeScenario, setActiveScenario] = useState<AnalysisScenario>(defaultScenario);

  // System Auto-Detection of Analysis Mode based on staged imagery
  useEffect(() => {
    if (images.length <= 1) {
      setMode('single');
      return;
    }

    // 2 or more images
    const isFirstSar = images[0]?.name.toLowerCase().includes('sar') || 
                       images[0]?.name.toLowerCase().includes('s1') || 
                       images[0]?.modality?.toLowerCase().includes('sar');
    const isSecondSar = images[1]?.name.toLowerCase().includes('sar') || 
                        images[1]?.name.toLowerCase().includes('s1') || 
                        images[1]?.modality?.toLowerCase().includes('sar');

    if ((isFirstSar && !isSecondSar) || (!isFirstSar && isSecondSar)) {
      setMode('optical-sar');
    } else {
      setMode('bi-temporal');
    }
  }, [images]);

  // Analysis State
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingStepIndex, setProcessingStepIndex] = useState(0);
  const [currentResult, setCurrentResult] = useState<AnalysisResultData | null>(null);
  const [savedSuccess, setSavedSuccess] = useState(false);
  const [isDownloadingPdf, setIsDownloadingPdf] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Step definition with user-friendly plain English descriptions
  const agentSteps: AgentProcessStep[] = [
    { id: '1', title: 'Input verified', detail: 'Image format and coordinates confirmed', status: 'completed' },
    { id: '2', title: 'Question understood', detail: 'Question analyzed and target areas identified', status: 'completed' },
    { id: '3', title: 'Mode selected', detail: `${mode === 'bi-temporal' ? 'Change Detection' : mode === 'optical-sar' ? 'Radar + Optical Analysis' : 'Single Image Analysis'} selected`, status: 'completed' },
    { id: '4', title: 'Model ready', detail: mode === 'bi-temporal' ? 'Change Detection Model' : mode === 'optical-sar' ? 'Radar & Optical Model' : 'High-Accuracy Detection Model', status: 'completed' },
    { id: '5', title: 'Running analysis...', detail: 'Running AI analysis on satellite imagery', status: 'running' },
    { id: '6', title: 'Finding visual highlights', detail: 'Highlighting detected areas and differences', status: 'pending' },
    { id: '7', title: 'Preparing response', detail: 'Checking analysis reliability and preparing the explanation', status: 'pending' }
  ];

  // When scenario changes
  const handleSelectScenario = (sc: AnalysisScenario) => {
    setActiveScenario(sc);
    setMode(sc.mode);
    setImages(sc.images);
    setQuery(sc.defaultQuery);
    setCurrentResult(null);
    setSavedSuccess(false);
  };

  const handleAddImage = (newImg: UploadedImageMeta) => {
    setImages(prev => [...prev, newImg]);
  };

  const handleRemoveImage = (id: string) => {
    setImages(prev => prev.filter(img => img.id !== id));
  };

  const handleUpdateImage = (id: string, updates: Partial<UploadedImageMeta>) => {
    setImages(prev => prev.map(img => img.id === id ? { ...img, ...updates } : img));
  };

  // Run the full authentic agentic analysis workflow
  const handleAnalyze = async () => {
    if (!query.trim() || isProcessing) return;

    setIsProcessing(true);
    setErrorMessage(null);
    setCurrentResult(null);
    setSavedSuccess(false);
    setProcessingStepIndex(0);

    const stepTimers: Array<ReturnType<typeof setTimeout>> = [
      setTimeout(() => setProcessingStepIndex(1), 250),
      setTimeout(() => setProcessingStepIndex(2), 500),
      setTimeout(() => setProcessingStepIndex(3), 800),
      setTimeout(() => setProcessingStepIndex(4), 1100),
      setTimeout(() => setProcessingStepIndex(5), 1400)
    ];

    try {
      const primaryFile = images[0]?.fileObject;
      const primaryServerPath = images[0]?.serverPath || images[0]?.name;
      const secondaryFile = images[1]?.fileObject;
      const secondaryServerPath = images[1]?.serverPath || images[1]?.name;

      const realApiResult = await SatQueryApiService.runAnalysis({
        queryText: query,
        imagePath: primaryServerPath,
        file: primaryFile,
        secondaryImagePath: secondaryServerPath,
        secondaryFile: secondaryFile,
        primaryTimestamp: images[0]?.acquisitionDate,
        secondaryTimestamp: images[1]?.acquisitionDate,
        confidenceThreshold: 0.45,
        enablePhysicsVerification: true
      });

      setProcessingStepIndex(6);

      if (realApiResult && realApiResult.success) {
        setProcessingStepIndex(7);
        const stats = realApiResult.statistics;
        const audit = realApiResult.audit_trace;
        const urls = realApiResult.urls;
        const hasTrainedWeights = stats.specialist_metadata?.weights_loaded === true;
        const isRgbOnly = String(stats.sensor_info || '').toUpperCase() === 'STANDARD_RGB';
        const isChangeComparison = realApiResult.task_type === 'change_detection'
          || stats.specialist_metadata?.change_comparison_requested === true;
        const comparisonAvailable = !isChangeComparison
          || stats.specialist_metadata?.comparison_available === true;
        const rightVisual = isChangeComparison && !comparisonAvailable
          ? undefined
          : urls?.overlay_url || urls?.mask_url || urls?.heatmap_url || undefined;
        const alignmentMethod = stats.specialist_metadata?.comparison_alignment?.method;
        const reliabilityMeta = stats.specialist_metadata?.reliability_assessment;
        const isAdjacentTiles = stats.specialist_metadata?.tile_adjacency?.adjacent === true
          || reliabilityMeta?.adjacent_tiles === true;
        const alignmentLabel = !comparisonAvailable
          ? (isAdjacentTiles ? 'Neighboring tiles (not the same place)' : 'Not established')
          : alignmentMethod === 'shared_georeferenced_grid'
            ? 'Shared map grid'
            : alignmentMethod === 'geospatial_reprojection'
              ? 'Map-aligned'
              : alignmentMethod === 'feature_based_affine'
                ? 'Visual match only'
                : 'Not recorded';
        const appearanceTotals = stats.specialist_metadata?.image_appearance_summaries || [];
        const mappedBoxes = (realApiResult.bounding_boxes && realApiResult.bounding_boxes.length > 0
          ? realApiResult.bounding_boxes
          : stats.bounding_boxes) as AnalysisResultData['evidence']['boundingBoxes'];
        const hasGroundScale = isChangeComparison
          ? stats.specialist_metadata?.comparison_ground_scale_available === true
          : stats.specialist_metadata?.georeferencing_available === true;
        const isCandidateResult = !hasTrainedWeights || audit.verdict === 'REJECTED';
        const categoryLabels: Record<string, string> = {
          urban: 'Possible built-up pattern',
          cropland: 'Possible vegetation pattern',
          dense_forest: 'Possible dense vegetation pattern',
          shrubland: 'Possible sparse vegetation pattern',
          water: 'Possible water-like pattern',
          barren: 'Possible bare-land pattern',
          open_water: 'Possible water-like radar pattern',
          urban_double_bounce: 'Possible built-up radar pattern',
          forest: 'Possible vegetation-like radar pattern'
        };
        const queryLower = query.toLowerCase();
        const categoryFocus = [
          { terms: ['water', 'flood', 'lake', 'river', 'reservoir', 'wetland'], categories: ['water', 'open_water'] },
          { terms: ['vegetation', 'crop', 'forest', 'tree', 'agriculture', 'plant'], categories: ['cropland', 'dense_forest', 'shrubland', 'forest'] },
          { terms: ['urban', 'built', 'building', 'settlement', 'infrastructure'], categories: ['urban', 'urban_double_bounce'] },
          { terms: ['bare land', 'barren', 'soil', 'sand'], categories: ['barren'] }
        ].find(group => group.terms.some(term => queryLower.includes(term)));
        const categoryStats = isRgbOnly || isChangeComparison ? [] : Object.entries(stats.specialist_metadata?.class_distribution || {})
          .map(([category, value]) => ({ category, value: Number(value) }))
          .filter(item => Number.isFinite(item.value) && item.value > 0)
          .filter(item => !categoryFocus || categoryFocus.categories.includes(item.category))
          .sort((a, b) => b.value - a.value)
          .slice(0, 2)
          .map(item => ({
            label: categoryLabels[item.category] || `Possible ${item.category.replace(/_/g, ' ')} pattern`,
            value: `~${item.value.toFixed(1)}%`,
            ratio: item.value
          }));

        const newResultData: AnalysisResultData = {
          id: `AN-${audit.trace_id?.slice(0, 8) || Date.now().toString().slice(-4)}`,
          query,
          task: `${realApiResult.task_type.replace(/_/g, ' ').toUpperCase()} Reasoning`,
          taskType: (realApiResult.task_type as any) || 'grounding',
          mode,
          answer: realApiResult.summary_text,
          confidence: hasTrainedWeights ? Math.round((stats.mean_probability || 0) * 100) : 0,
          confidenceLevel: !hasTrainedWeights
            ? 'Preliminary'
            : stats.mean_probability >= 0.7 ? 'High' : 'Medium',
          timestamp: audit.timestamp || new Date().toISOString(),
          modelsUsed: hasTrainedWeights
            ? [audit.specialist_model, audit.controller_model]
            : isChangeComparison && !comparisonAvailable
              ? ['Image alignment checks', audit.controller_model]
              : ['Spectral band rules (no trained specialist weights)', audit.controller_model],
          executionSummary: {
            task: realApiResult.task_type,
            inputSummary: isChangeComparison && !comparisonAvailable
              ? (isAdjacentTiles
                ? 'Two satellite images received; they join as neighboring tiles, so a same-place change map was not run.'
                : 'Two satellite images received; change analysis was not run because their alignment could not be established.')
              : `Analysis of ${images[0]?.name || 'Satellite Scene'} (${stats.detected_pixel_count.toLocaleString()} pixels delineated)`,
            selectedTools: [
              ...(isChangeComparison && !comparisonAvailable
                ? ['Image alignment validation']
                : ['Radiometric Calibration', hasTrainedWeights ? audit.specialist_model : 'Spectral band rules']),
              audit.controller_model,
              ...(isChangeComparison && !comparisonAvailable
                ? []
                : ['Physics Index Verifier', 'GeoJSON Vectorizer'])
            ],
            pipeline: [
              'Ingestion',
              ...(isChangeComparison && !comparisonAvailable
                ? ['CRS/grid inspection', 'Feature-based alignment attempt; comparison declined']
                : [
                    'Radiometric Calibration',
                    hasTrainedWeights ? 'Trained specialist inference' : 'Preliminary spectral band rules',
                    'Physics Sanity Verification'
                  ]),
              `Report generation (${audit.controller_model})`
            ],
            latencyMs: Math.round(audit.execution_time_ms) || 68,
            status: 'Completed',
            details: hasTrainedWeights
              ? `Physics Grounding Verdict: ${audit.verdict}`
              : 'Preliminary spectral estimate; physics checks do not verify target identity.'
          },
          evidence: {
            type: (realApiResult.task_type as any) || 'grounding',
            comparisonAvailable: isChangeComparison ? comparisonAvailable : undefined,
            comparisonStatus: isChangeComparison
              ? stats.specialist_metadata?.comparison_limitation
                || stats.specialist_metadata?.comparison_alignment?.reason
                || 'Images aligned for comparison.'
              : undefined,
            comparisonMethod: isChangeComparison
              ? stats.specialist_metadata?.comparison_alignment?.method
              : undefined,
            mosaic: urls?.mosaic_url ? {
              visual: urls.mosaic_url,
              label: 'Stitched neighboring tiles',
              legend: 'The dashed seam is where the two tiles join. This is a mosaic of adjacent ground, not a before-and-after overlay.'
            } : undefined,
            reliability: reliabilityMeta ? {
              level: reliabilityMeta.level,
              label: reliabilityMeta.label,
              spatialAligned: reliabilityMeta.spatial_aligned,
              adjacentTiles: reliabilityMeta.adjacent_tiles,
              classificationReliable: reliabilityMeta.classification_reliable,
              checks: reliabilityMeta.checks
            } : undefined,
            comparisonRegions: stats.specialist_metadata?.comparison_regions as AnalysisResultData['evidence']['comparisonRegions'],
            changeInsights: stats.specialist_metadata?.change_insights as AnalysisResultData['evidence']['changeInsights'],
            vlmVisualUnderstanding: stats.specialist_metadata?.vlm_visual_understanding as AnalysisResultData['evidence']['vlmVisualUnderstanding'],
            appearanceComparison: appearanceTotals.length >= 2 ? {
              image1: {
                dark_green: appearanceTotals[0]?.totals?.dark_green_percentage,
                bright_green: appearanceTotals[0]?.totals?.bright_green_percentage,
                tan_brown: appearanceTotals[0]?.totals?.tan_brown_percentage
              },
              image2: {
                dark_green: appearanceTotals[1]?.totals?.dark_green_percentage,
                bright_green: appearanceTotals[1]?.totals?.bright_green_percentage,
                tan_brown: appearanceTotals[1]?.totals?.tan_brown_percentage
              },
              classificationReliable: reliabilityMeta?.classification_reliable === true
            } : undefined,
            imageA: {
              visual: realApiResult.primary_preview_url || images[0]?.previewUrl
                || (isChangeComparison ? 'linear-gradient(135deg, #1e293b, #334155)' : activeScenario.result.evidence.imageA?.visual)
                || 'linear-gradient(135deg, #1e293b, #334155)',
              label: images[0]?.name || 'Primary Input Raster',
              date: stats.specialist_metadata?.acquisition_dates?.[0]
                || (images[0]?.acquisitionDate !== 'Not recorded' ? images[0]?.acquisitionDate : undefined)
            },
            imageB: (images.length > 1 || realApiResult.secondary_preview_url) ? {
              visual: realApiResult.secondary_preview_url || images[1]?.previewUrl
                || (isChangeComparison ? 'linear-gradient(135deg, #020617, #1e293b)' : activeScenario.result.evidence.imageB?.visual)
                || 'linear-gradient(135deg, #020617, #1e293b)',
              label: images[1]?.name || 'Secondary Raster (T2 / SAR)',
              date: stats.specialist_metadata?.acquisition_dates?.[1]
                || (images[1]?.acquisitionDate !== 'Not recorded' ? images[1]?.acquisitionDate : undefined)
            } : activeScenario.result.evidence.imageB,
            changeMap: rightVisual ? {
              visual: rightVisual,
              label: urls?.overlay_url
                ? `${hasTrainedWeights ? 'Specialist' : 'Preliminary band-rule'} overlay${hasGroundScale ? ` (${stats.area_hectares.toFixed(1)} ha)` : ''}`
                : 'AI Evidence Mask'
            } : isChangeComparison && !comparisonAvailable
              ? undefined
              : (activeScenario.result.evidence.changeMap || {
              visual: realApiResult.primary_preview_url || images[0]?.previewUrl || '',
              label: 'AI Evidence Mask & Delineation'
            }),
            heatmap: isChangeComparison && comparisonAvailable && urls?.heatmap_url ? {
              visual: urls.heatmap_url,
              label: 'Candidate difference heatmap',
              legend: hasTrainedWeights
                ? 'Model score; not certainty'
                : 'Preliminary image-value difference signal; not model confidence'
            } : undefined,
            boundingBoxes: mappedBoxes,
            stats: [
              ...(hasGroundScale && comparisonAvailable ? [{
                label: isCandidateResult ? 'Candidate Area' : 'Estimated Area',
                value: `~${stats.area_hectares.toFixed(1)} ha`
              }] : []),
              ...(comparisonAvailable ? [{
                label: isChangeComparison && isRgbOnly
                  ? 'Pixels with color differences'
                  : isCandidateResult ? 'Candidate Coverage' : 'Image Coverage',
                value: `~${stats.coverage_percentage.toFixed(1)}%`,
                ratio: stats.coverage_percentage
              }] : []),
              ...categoryStats,
              ...(isChangeComparison ? [{
                label: 'Image alignment',
                value: alignmentLabel
              }] : []),
              {
                label: isChangeComparison
                  ? 'Analysis reliability'
                  : 'Signal Checks',
                value: reliabilityMeta?.label
                  || (isChangeComparison && !comparisonAvailable
                    ? (isAdjacentTiles ? 'Neighboring tiles — not temporal change' : 'Not run — images not aligned')
                    : hasTrainedWeights
                      ? isChangeComparison ? 'Model-assisted candidate result' : audit.verdict
                      : isChangeComparison
                        ? 'Preliminary; land cover not classified'
                      : 'Do not confirm land cover')
              }
            ]
          },
          artifacts: realApiResult.artifacts as any,
          urls: realApiResult.urls as any
        };
        setCurrentResult(newResultData);

        // Automatically push completed report to saved reports
        if (onSaveReport) {
          const autoReport: ReportItem = {
            id: `rep-${audit.trace_id?.slice(0, 8) || Date.now().toString().slice(-4)}`,
            title: `${newResultData.task}: ${query.slice(0, 45)}...`,
            query: newResultData.query,
            date: new Date().toISOString().replace('T', ' ').slice(0, 16) + ' UTC',
            task: newResultData.task,
            confidence: newResultData.confidence,
            confidenceLevel: newResultData.confidenceLevel,
            answer: newResultData.answer,
            modelsUsed: newResultData.modelsUsed,
            executionTime: `${newResultData.executionSummary.latencyMs} ms`,
            status: 'Generated',
            inputSummary: newResultData.executionSummary.inputSummary,
            evidenceVisual: rightVisual || newResultData.evidence.imageA?.visual,
            tags: [newResultData.task, newResultData.mode],
            fullAnalysis: newResultData
          };
          onSaveReport(autoReport);
        }
      } else {
        setErrorMessage('The AI inference engine returned an empty response. Please retry.');
      }
    } catch (err: any) {
      console.error('Analysis execution error:', err);
      const msg = err?.message || '';
      const isColdStart = msg.includes('502') || 
                          msg.includes('503') || 
                          msg.includes('504') || 
                          msg.toLowerCase().includes('cold start') ||
                          msg.toLowerCase().includes('bad gateway') ||
                          msg.toLowerCase().includes('spinning up');
      if (isColdStart) {
        setErrorMessage('The SatQuery AI cloud engine is currently waking up from sleep on Render Free Tier (~45s cold start). Please wait a moment and click "Execute Reasoning" again.');
      } else {
        setErrorMessage(msg || 'Inference query encountered an error. Please verify the satellite raster format (.tif, .tiff) and retry.');
      }
    } finally {
      stepTimers.forEach(t => clearTimeout(t));
      setIsProcessing(false);
    }
  };


  const handleSaveToReports = () => {
    if (!currentResult) return;

    const newReport: ReportItem = {
      id: `rep-${Date.now().toString().slice(-4)}`,
      title: `${activeScenario.title}: ${query.slice(0, 45)}...`,
      query: currentResult.query,
      date: new Date().toISOString().replace('T', ' ').slice(0, 16) + ' UTC',
      task: currentResult.task,
      confidence: currentResult.confidence,
      confidenceLevel: currentResult.confidenceLevel,
      answer: currentResult.answer,
      modelsUsed: currentResult.modelsUsed,
      executionTime: `${currentResult.executionSummary.latencyMs} ms`,
      status: 'Generated',
      inputSummary: currentResult.executionSummary.inputSummary,
      evidenceVisual: currentResult.evidence.changeMap?.visual || currentResult.evidence.imageA?.visual,
      tags: [currentResult.task, currentResult.mode],
      fullAnalysis: currentResult
    };

    if (onSaveReport) {
      onSaveReport(newReport);
    }
    setSavedSuccess(true);
    setTimeout(() => setSavedSuccess(false), 4000);
  };

  const handleDownloadCurrentPdf = async () => {
    if (!currentResult) return;
    setIsDownloadingPdf(true);
    try {
      const rep: ReportItem = {
        id: currentResult.id.replace('AN-', 'REP-'),
        title: `${currentResult.task}: ${query.slice(0, 45)}`,
        query: currentResult.query,
        date: new Date().toISOString().replace('T', ' ').slice(0, 16) + ' UTC',
        task: currentResult.task,
        confidence: currentResult.confidence,
        confidenceLevel: currentResult.confidenceLevel,
        answer: currentResult.answer,
        modelsUsed: currentResult.modelsUsed,
        executionTime: `${currentResult.executionSummary.latencyMs} ms`,
        status: 'Generated',
        inputSummary: currentResult.executionSummary.inputSummary,
        evidenceVisual: currentResult.evidence.changeMap?.visual || currentResult.evidence.imageA?.visual,
        tags: [currentResult.task, currentResult.mode],
        fullAnalysis: currentResult
      };
      await PdfReportService.downloadReportPdf(rep);
    } catch (err) {
      console.error('Error downloading PDF report:', err);
    } finally {
      setIsDownloadingPdf(false);
    }
  };

  const renderFormattedAnswer = (text: string) => {
    if (!text) return null;
    const renderLines = (section: string) => (
      <div className="space-y-2">
        {section.split('\n').map((line, lIdx) => {
          if (!line.trim()) return <div key={lIdx} className="h-1.5" />;
          const isMarkdownHeading = /^#{1,3}\s/.test(line);
          const displayLine = line.replace(/^#{1,3}\s/, '').replace(/^- /, '• ');
          const parts = displayLine.split(/(\*\*.*?\*\*)/g);
          const isHeader = isMarkdownHeading || line.startsWith('🎯') || line.startsWith('🛰️') || line.startsWith('• Direct Answer:');
          return (
            <div
              key={lIdx}
              className={`leading-relaxed text-sm sm:text-base ${
                isHeader
                  ? `${line.startsWith('# ') ? 'text-lg' : 'text-base'} font-bold text-slate-900`
                  : 'text-slate-700'
              }`}
            >
              {parts.map((part, pIdx) => {
                if (part.startsWith('**') && part.endsWith('**')) {
                  return (
                    <strong key={pIdx} className="font-bold text-blue-700">
                      {part.slice(2, -2)}
                    </strong>
                  );
                }
                return part;
              })}
            </div>
          );
        })}
      </div>
    );
    const technicalSection = text.match(/(?:^|\n)## Technical Details\s*\n/);
    if (!technicalSection || technicalSection.index === undefined) {
      return renderLines(text);
    }

    const mainReport = text.slice(0, technicalSection.index);
    const technicalDetails = text.slice(technicalSection.index + technicalSection[0].length);
    return (
      <div className="space-y-4">
        {renderLines(mainReport)}
        <details className="rounded-xl border border-slate-200 bg-white">
          <summary className="cursor-pointer px-4 py-3 text-sm font-bold text-slate-700">
            Technical Details
          </summary>
          <div className="border-t border-slate-200 px-4 py-3">
            {renderLines(technicalDetails)}
          </div>
        </details>
      </div>
    );
  };

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8 animate-in fade-in duration-200">
      {/* Workspace Header */}
      <div className="border-b border-slate-200 pb-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-bold text-blue-600 uppercase">
            <Compass className="w-4 h-4 text-blue-600" />
            <span>Analysis Workspace</span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-black tracking-tight text-slate-900 mt-1">
            New Analysis
          </h1>
          <p className="text-xs sm:text-sm text-slate-500 mt-1">
            Upload satellite images and ask a question in plain English.
          </p>
        </div>

        {/* Action controls */}
        <div className="flex items-center gap-2">
          {onViewReports && (
            <button
              onClick={onViewReports}
              className="px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-xs font-semibold text-slate-700 hover:border-blue-400 hover:text-blue-600 transition-colors flex items-center gap-1.5 cursor-pointer shadow-xs"
            >
              <FileText className="w-3.5 h-3.5 text-blue-600" />
              <span>Saved Reports</span>
            </button>
          )}
        </div>
      </div>

      {/* Image Upload & Dynamic Configuration */}
      <ImageUploader
        mode={mode}
        images={images}
        onAddImage={handleAddImage}
        onRemoveImage={handleRemoveImage}
        onUpdateImage={handleUpdateImage}
      />

      {/* Natural Language Query */}
      <QueryBox
        query={query}
        onChangeQuery={setQuery}
        onAnalyze={handleAnalyze}
        isProcessing={isProcessing}
        disabled={images.length === 0}
      />

      {/* Error / Cold-Start Alert Banner */}
      {errorMessage && !isProcessing && (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-amber-900 flex items-start justify-between gap-3 animate-in fade-in duration-200">
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
            <div className="text-sm">
              <p className="font-bold text-amber-950">AI Engine Notification</p>
              <p className="mt-0.5 text-amber-800">{errorMessage}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setErrorMessage(null)}
            className="text-amber-700 hover:text-amber-900 text-xs font-semibold px-2 py-1 rounded hover:bg-amber-100 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Agent Processing UI */}
      {isProcessing && (
        <AgentProcessingView
          currentStepIndex={processingStepIndex}
          steps={agentSteps}
          selectedTask={activeScenario.result.selectedTask}
          selectedModel={activeScenario.result.modelsUsed[0]}
        />
      )}

      {/* Results Interface & Evidence Viewer */}
      {currentResult && !isProcessing && (
        <div className="space-y-6 pt-4 animate-in fade-in duration-300">
          {/* Results Header (Final Answer + Confidence Badge) */}
          <div className="p-6 sm:p-7 rounded-2xl bg-white border border-slate-200 shadow-sm space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-200 pb-3">
              <div className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
                <span className="text-xs uppercase tracking-wider text-slate-500 font-bold">
                  Answer • {currentResult.task}
                </span>
              </div>

              {/* Confidence Badge */}
              <div className="flex items-center gap-2">
                <span className={`px-3 py-1 rounded-full border text-xs font-bold flex items-center gap-1.5 ${
                  currentResult.confidenceLevel === 'Preliminary'
                    ? 'bg-amber-50 border-amber-200 text-amber-900'
                    : 'bg-emerald-50 border-emerald-200 text-emerald-800'
                }`}>
                  {currentResult.confidenceLevel === 'Preliminary' ? (
                    <AlertCircle className="w-3.5 h-3.5 text-amber-600" />
                  ) : (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                  )}
                  <span>
                    {currentResult.confidenceLevel === 'Preliminary'
                      ? 'Preliminary estimate — trained weights unavailable'
                      : `${currentResult.confidence}% model score — not a certainty`}
                  </span>
                </span>
              </div>
            </div>

            {/* Final Answer Text */}
            <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-2">
              <div className="text-[11px] font-bold uppercase tracking-wider text-blue-600">
                Analysis Findings
              </div>
              {renderFormattedAnswer(currentResult.answer)}
            </div>

            {/* Action Bar: Save to Reports / Re-run */}
            <div className="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="text-slate-500">
                Models: {currentResult.modelsUsed.join(' + ')}
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={handleDownloadCurrentPdf}
                  disabled={isDownloadingPdf}
                  className="px-3.5 py-1.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-semibold text-xs flex items-center gap-1.5 transition-all shadow-xs cursor-pointer disabled:opacity-60"
                >
                  {isDownloadingPdf ? (
                    <>
                      <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                      <span>Generating PDF...</span>
                    </>
                  ) : (
                    <>
                      <Download className="w-3.5 h-3.5" />
                      <span>Download PDF</span>
                    </>
                  )}
                </button>

                <button
                  onClick={handleSaveToReports}
                  className={`px-3.5 py-1.5 rounded-xl border font-semibold text-xs flex items-center gap-1.5 transition-all cursor-pointer ${
                    savedSuccess
                      ? 'bg-emerald-600 text-white border-emerald-600 font-bold'
                      : 'bg-white border-slate-300 text-slate-800 hover:border-blue-400 hover:text-blue-600'
                  }`}
                >
                  <BookmarkPlus className="w-3.5 h-3.5" />
                  <span>{savedSuccess ? 'Saved to Reports!' : 'Save Report'}</span>
                </button>
              </div>
            </div>
          </div>

          {/* Visual Evidence Viewer */}
          <div className="space-y-2">
            <div className="text-xs uppercase tracking-wider text-slate-500 font-bold">
              Visual Results & Detected Areas
            </div>
            <EvidenceViewer result={currentResult} />
          </div>

          {/* Execution Summary */}
          <ExecutionSummary
            summary={currentResult.executionSummary}
            confidence={currentResult.confidence}
            confidenceLevel={currentResult.confidenceLevel}
          />
        </div>
      )}
    </div>
  );
};
