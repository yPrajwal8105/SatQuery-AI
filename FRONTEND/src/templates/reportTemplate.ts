import { ReportItem } from '../types';

/**
 * Generates an official, print-ready HTML document representation of a SatQuery AI inspection report.
 * Injects dynamic analysis metrics (Report ID, Question, Direct Answer, Confidence, Extent, etc.).
 */
export function generateReportHtml(report: ReportItem): string {
  const fullAnalysis = report.fullAnalysis;
  const stats = fullAnalysis?.evidence?.stats || [];
  const isPreliminary =
    report.confidenceLevel === 'Preliminary' ||
    fullAnalysis?.confidenceLevel === 'Preliminary';
  const htmlEntities: Record<string, string> = {
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  };
  const escapeHtml = (value: string) => value.replace(/[&<>"']/g, char => htmlEntities[char]);
  const formattedAnswer = (report.answer || '').split(/\r?\n/).map(line => {
    if (!line.trim()) return '<div class="answer-spacer"></div>';
    if (/^#{1,3}\s/.test(line)) {
      const depth = line.match(/^#+/)?.[0].length || 1;
      const heading = escapeHtml(line.replace(/^#{1,3}\s/, ''));
      return `<h${depth + 1} class="answer-heading">${heading}</h${depth + 1}>`;
    }

    const isBullet = line.startsWith('- ');
    const content = escapeHtml(isBullet ? line.slice(2) : line)
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    return isBullet
      ? `<div class="answer-bullet">&bull; ${content}</div>`
      : `<p>${content}</p>`;
  }).join('');
  
  // Extract quantitative metrics if available, or compute fallbacks
  const areaStat = stats.find(s => s.label.toLowerCase().includes('extent') || s.label.toLowerCase().includes('area'))?.value || 'Not recorded';
  const pixelStat = stats.find(s => s.label.toLowerCase().includes('pixel'))?.value || 'Not recorded';
  const coverageStat = stats.find(s => s.label.toLowerCase().includes('coverage'))?.value || 'Not recorded';
  const physicsVerdict = stats.find(s => s.label.toLowerCase().includes('physics') || s.label.toLowerCase().includes('signal'))?.value || 'Not recorded';

  const modelsUsedList = (report.modelsUsed && report.modelsUsed.length > 0)
    ? report.modelsUsed.join(', ')
    : 'Not recorded';

  return `
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>SatQuery AI Analysis Report - ${report.id}</title>
  <style>
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #0f172a;
      background-color: #ffffff;
      line-height: 1.5;
      font-size: 13px;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }
    .report-container {
      width: 800px;
      margin: 0 auto;
      padding: 36px 40px;
      background: #ffffff;
    }
    /* Header Section */
    .header-bar {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      border-bottom: 2px solid #2563eb;
      padding-bottom: 18px;
      margin-bottom: 24px;
    }
    .brand-title {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand-logo-icon {
      width: 38px;
      height: 38px;
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #2563eb;
      font-size: 18px;
      font-weight: 900;
    }
    .brand-name {
      font-size: 22px;
      font-weight: 900;
      letter-spacing: -0.5px;
      color: #0f172a;
    }
    .brand-name span {
      color: #2563eb;
    }
    .brand-subtitle {
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 1px;
      color: #64748b;
      font-weight: 700;
      margin-top: 1px;
    }
    .dossier-meta {
      text-align: right;
    }
    .dossier-badge {
      display: inline-block;
      padding: 3px 8px;
      background: #eff6ff;
      color: #1d4ed8;
      border: 1px solid #bfdbfe;
      border-radius: 4px;
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      margin-bottom: 4px;
    }
    .dossier-id {
      font-family: monospace;
      font-size: 11px;
      color: #475569;
      font-weight: 600;
    }

    /* Document Title */
    .doc-title-block {
      margin-bottom: 20px;
    }
    .doc-title {
      font-size: 18px;
      font-weight: 800;
      color: #0f172a;
      line-height: 1.3;
    }
    .doc-subtitle {
      font-size: 12px;
      color: #64748b;
      margin-top: 3px;
    }

    /* Metadata Grid */
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 12px 16px;
      margin-bottom: 22px;
    }
    .meta-item {
      font-size: 11px;
    }
    .meta-label {
      color: #64748b;
      text-transform: uppercase;
      font-size: 9px;
      font-weight: 700;
      letter-spacing: 0.5px;
      margin-bottom: 2px;
    }
    .meta-value {
      color: #0f172a;
      font-weight: 700;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    /* Section Card */
    .section-card {
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 18px;
      background: #ffffff;
    }
    .section-title {
      font-size: 11px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: #2563eb;
      margin-bottom: 8px;
      display: flex;
      align-items: center;
      gap: 6px;
    }

    /* Query Box */
    .query-callout {
      background: #eff6ff;
      border-left: 4px solid #2563eb;
      padding: 12px 14px;
      border-radius: 4px;
      font-size: 13px;
      font-weight: 600;
      color: #1e3a8a;
      margin-bottom: 18px;
    }

    /* Findings / Answer */
    .answer-body {
      font-size: 13px;
      color: #1e293b;
      line-height: 1.6;
    }
    .answer-body p {
      margin: 0 0 5px;
    }
    .answer-body .answer-heading {
      margin: 12px 0 5px;
      color: #1d4ed8;
      font-size: 13px;
    }
    .answer-body .answer-bullet {
      margin-left: 8px;
    }
    .answer-body .answer-spacer {
      height: 5px;
    }

    /* Metrics Table */
    .metrics-table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 6px;
    }
    .metrics-table th {
      background: #f8fafc;
      border-bottom: 1px solid #e2e8f0;
      text-align: left;
      padding: 8px 10px;
      font-size: 10px;
      text-transform: uppercase;
      color: #64748b;
      font-weight: 700;
    }
    .metrics-table td {
      border-bottom: 1px solid #f1f5f9;
      padding: 8px 10px;
      font-size: 12px;
      font-weight: 600;
      color: #0f172a;
    }
    .metrics-table tr:last-child td {
      border-bottom: none;
    }
    .badge-high {
      display: inline-block;
      background: #ecfdf5;
      color: #065f46;
      border: 1px solid #a7f3d0;
      padding: 2px 6px;
      border-radius: 4px;
      font-weight: 700;
      font-size: 11px;
    }
    .badge-medium {
      display: inline-block;
      background: #fffbeb;
      color: #92400e;
      border: 1px solid #fde68a;
      padding: 2px 6px;
      border-radius: 4px;
      font-weight: 700;
      font-size: 11px;
    }

    /* Audit & Verification */
    .audit-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      font-size: 11px;
      margin-top: 6px;
    }
    .audit-box {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 10px 12px;
    }

    /* Footer */
    .report-footer {
      margin-top: 30px;
      padding-top: 14px;
      border-top: 1px solid #e2e8f0;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 10px;
      color: #94a3b8;
    }
    .verified-stamp {
      display: flex;
      align-items: center;
      gap: 6px;
      font-weight: 700;
      color: #059669;
      text-transform: uppercase;
      font-size: 10px;
      letter-spacing: 0.5px;
    }
    .stamp-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #10b981;
    }
    .preliminary-stamp {
      display: flex;
      align-items: center;
      gap: 6px;
      font-weight: 700;
      color: #b45309;
      text-transform: uppercase;
      font-size: 10px;
      letter-spacing: 0.5px;
    }
    .preliminary-stamp .stamp-dot {
      background: #f59e0b;
    }
  </style>
</head>
<body>
  <div class="report-container" id="satquery-report-dossier">
    <!-- Header -->
    <div class="header-bar">
      <div class="brand-title">
        <div class="brand-logo-icon">🛰️</div>
        <div>
          <div class="brand-name">SatQuery <span>AI</span></div>
          <div class="brand-subtitle">Satellite image explanation and analysis summary</div>
        </div>
      </div>
      <div class="dossier-meta">
        <div class="dossier-badge">Inspection Dossier</div>
        <div class="dossier-id">REF: ${report.id}</div>
        <div class="dossier-id">${report.date}</div>
      </div>
    </div>

    <!-- Title Block -->
    <div class="doc-title-block">
      <h1 class="doc-title">${report.title}</h1>
      <div class="doc-subtitle">Task: <strong>${report.task}</strong> • Analysis status: <strong>${isPreliminary ? 'Preliminary estimate' : 'Model score available; not certainty'}</strong></div>
    </div>

    <!-- Metadata Grid -->
    <div class="meta-grid">
      <div class="meta-item">
        <div class="meta-label">Task Type</div>
        <div class="meta-value">${report.task}</div>
      </div>
      <div class="meta-item">
        <div class="meta-label">Input Imagery</div>
        <div class="meta-value">${report.inputSummary || 'Primary Satellite GeoTIFF'}</div>
      </div>
      <div class="meta-item">
        <div class="meta-label">Inference Latency</div>
        <div class="meta-value">${report.executionTime || 'Not recorded'}</div>
      </div>
      <div class="meta-item">
        <div class="meta-label">${isPreliminary ? 'Analysis Status' : 'Model Score'}</div>
        <div class="meta-value"><span class="${isPreliminary ? 'badge-medium' : 'badge-high'}">${
          isPreliminary ? 'Preliminary band-based estimate' : `${report.confidence}% (not certainty)`
        }</span></div>
      </div>
    </div>

    <!-- Question / Query -->
    <div class="section-title">Analysis Question / Inquiry</div>
    <div class="query-callout">
      "${report.query}"
    </div>

    <!-- Answer & Findings -->
    <div class="section-card">
      <div class="section-title">Executive Findings & Reasoning</div>
      <div class="answer-body">${formattedAnswer}</div>
    </div>

    <!-- Quantitative Remote Sensing Metrics -->
    <div class="section-card">
      <div class="section-title">Quantitative Satellite Feature Delineation</div>
      <table class="metrics-table">
        <thead>
          <tr>
            <th>Measurement Property</th>
            <th>Observed Value</th>
            <th>What this means</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Estimated Surface Extent</td>
            <td><strong>${areaStat}</strong></td>
            <td>Pixels highlighted by the analysis; not confirmed feature area</td>
          </tr>
          <tr>
            <td>Delineated Pixel Footprint</td>
            <td><strong>${pixelStat}</strong></td>
            <td>Number of pixels in the highlighted mask</td>
          </tr>
          <tr>
            <td>Scene Coverage Percentage</td>
            <td><strong>${coverageStat}</strong></td>
            <td>Share of the image that was highlighted</td>
          </tr>
          <tr>
            <td>Signal consistency checks</td>
            <td><strong>${physicsVerdict}</strong></td>
            <td>Checks do not confirm the land-cover type</td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Neural Execution Trace & Quality Assurance -->
    <div class="section-card">
      <div class="section-title">Observable Execution Audit Trace</div>
      <div class="audit-grid">
        <div class="audit-box">
          <div class="meta-label">Specialist Neural Model</div>
          <div class="meta-value">${modelsUsedList}</div>
        </div>
        <div class="audit-box">
          <div class="meta-label">Quality Assurance Verification</div>
          <div class="meta-value">${
            isPreliminary
              ? 'Specialist weights unavailable; spectral thresholds only'
              : 'Trained specialist model was available; its score is not a guarantee'
          }</div>
        </div>
      </div>
    </div>

    <!-- Footer -->
    <div class="report-footer">
      <div class="${isPreliminary ? 'preliminary-stamp' : 'verified-stamp'}">
        <span class="stamp-dot"></span>
        <span>${
          isPreliminary
            ? 'Preliminary estimate — not a verified detection'
            : 'Generated by SatQuery AI Geospatial Engine'
        }</span>
      </div>
      <div>Generated automatically by SatQuery AI</div>
    </div>
  </div>
</body>
</html>
  `.trim();
}
