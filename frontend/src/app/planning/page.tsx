"use client";

import { useState, useCallback, useRef, useMemo, DragEvent, ChangeEvent } from "react";
import Navbar from "@/components/Navbar";
import { motion, AnimatePresence } from "framer-motion";
import {
  Upload,
  FileSpreadsheet,
  ChevronRight,
  ChevronLeft,
  Sparkles,
  CalendarDays,
  Flame,
  Check,
  AlertTriangle,
  Lightbulb,
  Target,
  ArrowRight,
  Clipboard,
  X,
  Zap,
  TrendingUp,
  ShieldCheck,
  Eye,
  Package,
  Tag,
} from "lucide-react";

/* ─────────────────── Types ─────────────────── */

type DayStatus = "future" | "pending" | "completed" | "critical";

interface DayAlert {
  day: number;
  title: string;
  insight: string;
  actions: string[];
  riskLevel: "Low" | "Medium" | "High";
  categoryFocus: string;
}

/* ─────────────── CSV Helpers ─────────────── */

function parseCSV(raw: string): { headers: string[]; rows: string[][] } {
  const lines = raw
    .trim()
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  if (lines.length === 0) return { headers: [], rows: [] };
  const headers = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
  const rows = lines.slice(1).map((line) =>
    line.split(",").map((c) => c.trim().replace(/^"|"$/g, ""))
  );
  return { headers, rows };
}

const CATEGORY_COLUMNS = [
  "category",
  "cat_id",
  "dept_id",
  "product_category",
  "department",
  "type",
  "group",
  "class",
  "segment",
];

const PRODUCT_COLUMNS = [
  "item_id",
  "product",
  "sku",
  "product_name",
  "product_id",
  "item",
  "name",
  "item_name",
];

function detectColumn(headers: string[], candidates: string[]): string | null {
  const lower = headers.map((h) => h.toLowerCase());
  for (const c of candidates) {
    const idx = lower.indexOf(c);
    if (idx !== -1) return headers[idx];
  }
  return null;
}

function extractUnique(rows: string[][], headers: string[], col: string): string[] {
  const idx = headers.indexOf(col);
  if (idx === -1) return [];
  const set = new Set<string>();
  rows.forEach((r) => {
    if (r[idx] && r[idx].trim()) set.add(r[idx].trim());
  });
  return Array.from(set).sort();
}

function groupProductsByCategory(
  rows: string[][],
  headers: string[],
  catCol: string,
  prodCol: string
): Map<string, string[]> {
  const catIdx = headers.indexOf(catCol);
  const prodIdx = headers.indexOf(prodCol);
  const map = new Map<string, string[]>();
  rows.forEach((r) => {
    const cat = r[catIdx]?.trim();
    const prod = r[prodIdx]?.trim();
    if (!cat || !prod) return;
    if (!map.has(cat)) map.set(cat, []);
    if (!map.get(cat)!.includes(prod)) map.get(cat)!.push(prod);
  });
  return map;
}

/* ─────────────── Mock Grok Alerts ─────────────── */

const insightPool = [
  "Demand signals show an upward trajectory for this category. Ensure stock buffers are adequate to avoid potential shortages during peak windows.",
  "Consumer sentiment indicators are slightly negative — monitor competitor pricing closely and prepare to activate promotional levers if needed.",
  "Historical patterns suggest a seasonal dip is imminent. Reduce pending purchase orders to avoid excess holding costs over the next cycle.",
  "Weather disruptions in key distribution zones may delay inbound shipments. Proactively reach out to logistics partners for revised ETAs.",
  "Price elasticity analysis indicates a 12% discount would yield a 28% volume lift. Consider running a targeted flash sale for this segment.",
  "Cross-category correlation detected: rising trend in FOODS is pulling HOUSEHOLD demand up. Align replenishment schedules across both categories.",
  "Social media buzz around this product is trending 3x above baseline. Prepare for a potential viral demand spike within 48 hours.",
  "Inventory aging report shows 15% of current stock is nearing shelf-life expiry. Prioritise FIFO rotation and consider markdown strategy.",
  "Competitor launched a BOGO promotion on similar SKUs yesterday. Monitor your traffic and conversion rates for cannibalisation effects.",
  "Supply chain risk index elevated due to raw material price increases. Lock in forward contracts to hedge against further cost inflation.",
];

const actionPool = [
  "Review reorder points for top 5 SKUs in this category",
  "Check warehouse capacity for incoming shipments",
  "Coordinate with logistics on delivery schedule changes",
  "Analyse last 7 days of sales velocity trends",
  "Update safety stock levels based on current demand signals",
  "Run competitor price comparison for key products",
  "Prepare markdown strategy for slow-moving inventory",
  "Verify promotional calendar alignment with supply availability",
  "Escalate supplier delay to procurement team",
  "Brief store managers on expected demand shifts this week",
  "Audit forecast accuracy for the past 14-day window",
  "Test alternative vendor quotes for critical raw materials",
  "Schedule inventory count for high-value SKU locations",
  "Review customer returns data for quality red flags",
  "Align marketing team on upcoming campaign timing",
];

const titlePool = [
  "Monitor {} Inventory Levels",
  "Prepare {} Replenishment Strategy",
  "Review {} Demand Forecast Accuracy",
  "Optimise {} Supply Chain Flow",
  "Assess {} Pricing Competitiveness",
  "Evaluate {} Promotional Impact",
  "Investigate {} Sales Velocity Anomaly",
  "Validate {} Safety Stock Buffers",
  "Audit {} Supplier Performance",
  "Calibrate {} Reorder Triggers",
];

function generateAlerts(
  days: number,
  categories: string[],
  products: string[]
): DayAlert[] {
  const alerts: DayAlert[] = [];
  for (let d = 1; d <= days; d++) {
    const cat = categories[d % categories.length] || "General";
    const titleTemplate = titlePool[d % titlePool.length];
    const prodSample =
      products.length > 0 ? products[d % products.length] : cat;
    const riskLevels: ("Low" | "Medium" | "High")[] = ["Low", "Medium", "High"];
    // Make earlier days and every 5th day high risk for variety
    const riskLevel = d % 5 === 0 ? "High" : d % 3 === 0 ? "Medium" : "Low";
    const numActions = riskLevel === "High" ? 4 : riskLevel === "Medium" ? 3 : 2;
    const actions: string[] = [];
    for (let a = 0; a < numActions; a++) {
      actions.push(actionPool[(d * 3 + a) % actionPool.length]);
    }
    alerts.push({
      day: d,
      title: titleTemplate.replace("{}", prodSample),
      insight: insightPool[d % insightPool.length],
      actions,
      riskLevel,
      categoryFocus: cat,
    });
  }
  return alerts;
}

/* ─────────────── Preset Day Options ─────────────── */
const DAY_PRESETS = [7, 14, 30, 60, 90];

/* ═══════════════════════════════════════════════════
   MAIN COMPONENT
   ═══════════════════════════════════════════════════ */

export default function PlanningPage() {
  /* ── Steps 1 → 4 ── */
  const [currentStep, setCurrentStep] = useState(1);

  /* ── Step 1: CSV ── */
  const [csvRawText, setCsvRawText] = useState("");
  const [csvHeaders, setCsvHeaders] = useState<string[]>([]);
  const [csvRows, setCsvRows] = useState<string[][]>([]);
  const [isDragOver, setIsDragOver] = useState(false);
  const [csvFileName, setCsvFileName] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  /* ── Step 2: Detection ── */
  const [detectedCatCol, setDetectedCatCol] = useState<string | null>(null);
  const [detectedProdCol, setDetectedProdCol] = useState<string | null>(null);
  const [detectedCategories, setDetectedCategories] = useState<string[]>([]);
  const [productsByCategory, setProductsByCategory] = useState<Map<string, string[]>>(new Map());
  const [selectedCategories, setSelectedCategories] = useState<string[]>([]);
  const [selectedProducts, setSelectedProducts] = useState<string[]>([]);

  /* ── Step 3: Days ── */
  const [trackingDays, setTrackingDays] = useState<number>(30);
  const [customDays, setCustomDays] = useState("");
  const [isCustom, setIsCustom] = useState(false);

  /* ── Step 4: Streak + Alerts ── */
  const [dayStatuses, setDayStatuses] = useState<Map<number, DayStatus>>(new Map());
  const [selectedDay, setSelectedDay] = useState<number | null>(null);
  const [alerts, setAlerts] = useState<DayAlert[]>([]);

  /* ────── CSV Processing ────── */

  const processCSV = useCallback((raw: string, fileName?: string) => {
    const { headers, rows } = parseCSV(raw);
    if (headers.length === 0) return;
    setCsvRawText(raw);
    setCsvHeaders(headers);
    setCsvRows(rows);
    if (fileName) setCsvFileName(fileName);

    // Auto-detect columns
    const catCol = detectColumn(headers, CATEGORY_COLUMNS);
    const prodCol = detectColumn(headers, PRODUCT_COLUMNS);
    setDetectedCatCol(catCol);
    setDetectedProdCol(prodCol);

    if (catCol) {
      const cats = extractUnique(rows, headers, catCol);
      setDetectedCategories(cats);
      setSelectedCategories(cats);
      if (prodCol) {
        const grouped = groupProductsByCategory(rows, headers, catCol, prodCol);
        setProductsByCategory(grouped);
        const allProds: string[] = [];
        grouped.forEach((prods) => allProds.push(...prods));
        setSelectedProducts(allProds);
      }
    }

    setCurrentStep(2);
  }, []);

  const handleFileDrop = useCallback(
    (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setIsDragOver(false);
      const file = e.dataTransfer.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        processCSV(ev.target?.result as string, file.name);
      };
      reader.readAsText(file);
    },
    [processCSV]
  );

  const handleFileSelect = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        processCSV(ev.target?.result as string, file.name);
      };
      reader.readAsText(file);
    },
    [processCSV]
  );

  const handlePasteSubmit = useCallback(() => {
    if (csvRawText.trim()) processCSV(csvRawText, "pasted_data.csv");
  }, [csvRawText, processCSV]);

  /* ────── Step Navigation ────── */

  const confirmDetection = () => {
    setCurrentStep(3);
  };

  const startTracking = () => {
    const days = isCustom ? parseInt(customDays) || 30 : trackingDays;
    setTrackingDays(days);

    // Generate day statuses: day 1 = today (pending), rest = future
    const statuses = new Map<number, DayStatus>();
    for (let d = 1; d <= days; d++) {
      statuses.set(d, d === 1 ? "pending" : "future");
    }
    // Make some days critical for demo
    const critDays = [5, 10, 15, 20, 25, 30, 45, 60, 75, 90].filter(
      (d) => d <= days
    );
    critDays.forEach((d) => statuses.set(d, "critical"));
    setDayStatuses(statuses);

    // Generate mock Grok alerts
    const allProds = selectedProducts.length > 0 ? selectedProducts : ["General Product"];
    const allCats = selectedCategories.length > 0 ? selectedCategories : ["General"];
    const generated = generateAlerts(days, allCats, allProds);
    setAlerts(generated);

    setCurrentStep(4);
  };

  const markDayComplete = (day: number) => {
    setDayStatuses((prev) => {
      const next = new Map(prev);
      next.set(day, "completed");
      return next;
    });
  };

  /* ────── Computed Stats ────── */
  const streakStats = useMemo(() => {
    let completed = 0;
    let currentStreak = 0;
    let longestStreak = 0;
    let tempStreak = 0;
    const total = dayStatuses.size;

    for (let d = 1; d <= total; d++) {
      const status = dayStatuses.get(d);
      if (status === "completed") {
        completed++;
        tempStreak++;
        longestStreak = Math.max(longestStreak, tempStreak);
      } else {
        tempStreak = 0;
      }
    }
    // Current streak from most recent completed day
    for (let d = total; d >= 1; d--) {
      if (dayStatuses.get(d) === "completed") currentStreak++;
      else if (dayStatuses.get(d) !== "future") break;
    }

    return {
      completed,
      total,
      currentStreak,
      longestStreak,
      percentage: total > 0 ? Math.round((completed / total) * 100) : 0,
    };
  }, [dayStatuses]);

  const selectedDayAlert = useMemo(
    () => (selectedDay !== null ? alerts.find((a) => a.day === selectedDay) : null),
    [selectedDay, alerts]
  );

  /* ────── Toggle helpers ────── */
  const toggleCategory = (cat: string) => {
    setSelectedCategories((prev) =>
      prev.includes(cat) ? prev.filter((c) => c !== cat) : [...prev, cat]
    );
  };

  const toggleProduct = (prod: string) => {
    setSelectedProducts((prev) =>
      prev.includes(prod) ? prev.filter((p) => p !== prod) : [...prev, prod]
    );
  };

  /* ════════════════════════════════════════════
     RENDER
     ════════════════════════════════════════════ */

  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col font-sans overflow-hidden">
      <Navbar />

      {/* Background Ambience */}
      <div className="fixed inset-0 pointer-events-none z-0">
        <div className="absolute top-1/4 left-1/3 w-[600px] h-[600px] bg-accent/5 rounded-full blur-[200px]" />
        <div className="absolute bottom-1/4 right-1/4 w-[400px] h-[400px] bg-purple-500/5 rounded-full blur-[180px]" />
      </div>

      <main className="flex-1 pt-28 pb-12 px-6 relative z-10 max-w-[1400px] mx-auto w-full">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-3xl font-bold tracking-tight mb-2 flex items-center gap-3">
            <Sparkles className="w-7 h-7 text-accent" />
            Demand Tracking & Insights
          </h1>
          <p className="text-gray-400 text-sm max-w-xl">
            Upload your CSV data, auto-detect categories & products, set a tracking period, and get daily AI-powered action plans.
          </p>

          {/* Step Indicator */}
          <div className="flex items-center gap-2 mt-6">
            {[
              { n: 1, label: "Upload CSV" },
              { n: 2, label: "Detect" },
              { n: 3, label: "Set Period" },
              { n: 4, label: "Track" },
            ].map((step, i) => (
              <div key={step.n} className="flex items-center gap-2">
                <div
                  className={`
                    w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold transition-all duration-300
                    ${currentStep === step.n
                      ? "bg-accent text-black shadow-[0_0_15px_rgba(212,255,0,0.4)]"
                      : currentStep > step.n
                      ? "bg-accent/20 text-accent border border-accent/30"
                      : "bg-white/5 text-gray-500 border border-white/10"
                    }
                  `}
                >
                  {currentStep > step.n ? (
                    <Check className="w-4 h-4" />
                  ) : (
                    step.n
                  )}
                </div>
                <span
                  className={`text-xs font-medium hidden sm:inline ${
                    currentStep >= step.n ? "text-gray-200" : "text-gray-600"
                  }`}
                >
                  {step.label}
                </span>
                {i < 3 && (
                  <div
                    className={`w-8 h-px ${
                      currentStep > step.n ? "bg-accent/40" : "bg-white/10"
                    }`}
                  />
                )}
              </div>
            ))}
          </div>
        </div>

        {/* ═══ STEP CONTENT ═══ */}
        <AnimatePresence mode="wait">
          {/* ─────────── STEP 1: CSV UPLOAD ─────────── */}
          {currentStep === 1 && (
            <motion.div
              key="step1"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.35 }}
            >
              <div className="grid lg:grid-cols-2 gap-6">
                {/* File Drop Zone */}
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragOver(true);
                  }}
                  onDragLeave={() => setIsDragOver(false)}
                  onDrop={handleFileDrop}
                  onClick={() => fileInputRef.current?.click()}
                  className={`
                    relative group cursor-pointer rounded-2xl border-2 border-dashed p-12 flex flex-col items-center justify-center text-center
                    transition-all duration-300 min-h-[320px]
                    ${isDragOver
                      ? "border-accent bg-accent/5 shadow-[0_0_30px_rgba(212,255,0,0.15)]"
                      : "border-white/15 bg-card/40 hover:border-white/30 hover:bg-card/60"
                    }
                  `}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".csv"
                    className="hidden"
                    onChange={handleFileSelect}
                  />
                  <div
                    className={`w-16 h-16 rounded-2xl flex items-center justify-center mb-5 transition-all duration-300 ${
                      isDragOver
                        ? "bg-accent/20 border-accent/40"
                        : "bg-white/5 border-white/10"
                    } border`}
                  >
                    <Upload
                      className={`w-8 h-8 transition-colors ${
                        isDragOver ? "text-accent" : "text-gray-400"
                      }`}
                    />
                  </div>
                  <h3 className="text-lg font-bold text-white mb-2">
                    Drop your CSV file here
                  </h3>
                  <p className="text-sm text-gray-400 mb-4">
                    or click to browse files
                  </p>
                  <div className="flex items-center gap-2 text-xs text-gray-500">
                    <FileSpreadsheet className="w-3.5 h-3.5" />
                    Supports .csv files
                  </div>

                  {/* Animated corner accents */}
                  <div className="absolute top-3 left-3 w-6 h-6 border-t-2 border-l-2 border-accent/30 rounded-tl-lg opacity-0 group-hover:opacity-100 transition-opacity" />
                  <div className="absolute top-3 right-3 w-6 h-6 border-t-2 border-r-2 border-accent/30 rounded-tr-lg opacity-0 group-hover:opacity-100 transition-opacity" />
                  <div className="absolute bottom-3 left-3 w-6 h-6 border-b-2 border-l-2 border-accent/30 rounded-bl-lg opacity-0 group-hover:opacity-100 transition-opacity" />
                  <div className="absolute bottom-3 right-3 w-6 h-6 border-b-2 border-r-2 border-accent/30 rounded-br-lg opacity-0 group-hover:opacity-100 transition-opacity" />
                </div>

                {/* Paste Zone */}
                <div className="rounded-2xl border border-white/10 bg-card/40 backdrop-blur-md p-6 flex flex-col">
                  <div className="flex items-center gap-2 mb-4">
                    <Clipboard className="w-4 h-4 text-accent" />
                    <h3 className="font-bold text-white">
                      Or paste CSV data directly
                    </h3>
                  </div>
                  <textarea
                    value={csvRawText}
                    onChange={(e) => setCsvRawText(e.target.value)}
                    placeholder={`item_id,cat_id,store_id,sales\nFOODS_1_001,FOODS,CA_1,125\nHOBBIES_1_002,HOBBIES,TX_2,42\n...`}
                    className="flex-1 w-full bg-black/40 border border-white/10 rounded-xl p-4 text-sm font-mono text-gray-300 placeholder:text-gray-600 resize-none focus:outline-none focus:border-accent/40 transition-colors min-h-[200px]"
                  />
                  <button
                    onClick={handlePasteSubmit}
                    disabled={!csvRawText.trim()}
                    className={`
                      mt-4 w-full py-3 rounded-xl font-bold text-sm flex items-center justify-center gap-2 transition-all
                      ${csvRawText.trim()
                        ? "bg-accent text-black hover:bg-accent-light shadow-[0_0_15px_rgba(212,255,0,0.2)]"
                        : "bg-white/5 text-gray-500 cursor-not-allowed border border-white/10"
                      }
                    `}
                  >
                    Parse CSV Data
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </motion.div>
          )}

          {/* ─────────── STEP 2: AUTO-DETECTION ─────────── */}
          {currentStep === 2 && (
            <motion.div
              key="step2"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.35 }}
              className="space-y-6"
            >
              {/* Data Preview */}
              <div className="rounded-2xl border border-white/10 bg-card/40 backdrop-blur-md overflow-hidden">
                <div className="p-4 border-b border-white/10 bg-white/5 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <FileSpreadsheet className="w-4 h-4 text-accent" />
                    <h3 className="font-bold text-white text-sm">
                      Data Preview
                    </h3>
                    {csvFileName && (
                      <span className="text-xs font-mono text-gray-500 bg-white/5 px-2 py-0.5 rounded">
                        {csvFileName}
                      </span>
                    )}
                  </div>
                  <span className="text-xs text-gray-500">
                    {csvRows.length.toLocaleString()} rows × {csvHeaders.length} columns
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-white/10">
                        {csvHeaders.map((h, i) => (
                          <th
                            key={i}
                            className={`px-4 py-2.5 text-left font-mono font-medium ${
                              h === detectedCatCol
                                ? "text-purple-400 bg-purple-500/10"
                                : h === detectedProdCol
                                ? "text-cyan-400 bg-cyan-500/10"
                                : "text-gray-400"
                            }`}
                          >
                            {h}
                            {h === detectedCatCol && (
                              <span className="ml-1 text-[9px] uppercase bg-purple-500/20 px-1 rounded">
                                Category
                              </span>
                            )}
                            {h === detectedProdCol && (
                              <span className="ml-1 text-[9px] uppercase bg-cyan-500/20 px-1 rounded">
                                Product
                              </span>
                            )}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {csvRows.slice(0, 5).map((row, ri) => (
                        <tr
                          key={ri}
                          className="border-b border-white/5 hover:bg-white/5 transition-colors"
                        >
                          {row.map((cell, ci) => (
                            <td
                              key={ci}
                              className="px-4 py-2 font-mono text-gray-300"
                            >
                              {cell}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Detection Results */}
              <div className="grid md:grid-cols-2 gap-6">
                {/* Categories */}
                <div className="rounded-2xl border border-white/10 bg-card/40 backdrop-blur-md p-6">
                  <div className="flex items-center gap-2 mb-4">
                    <Tag className="w-5 h-5 text-purple-400" />
                    <h3 className="font-bold text-white">
                      Detected Categories
                    </h3>
                    {detectedCatCol && (
                      <span className="text-xs text-purple-400 font-mono bg-purple-500/10 px-2 py-0.5 rounded">
                        from &quot;{detectedCatCol}&quot;
                      </span>
                    )}
                  </div>
                  {detectedCategories.length > 0 ? (
                    <div className="flex flex-wrap gap-2">
                      {detectedCategories.map((cat) => {
                        const isSelected = selectedCategories.includes(cat);
                        return (
                          <button
                            key={cat}
                            onClick={() => toggleCategory(cat)}
                            className={`
                              px-3 py-1.5 rounded-lg text-sm font-medium transition-all duration-200
                              ${isSelected
                                ? "bg-purple-500/20 text-purple-300 border border-purple-500/40 shadow-[0_0_10px_rgba(168,85,247,0.15)]"
                                : "bg-white/5 text-gray-500 border border-white/10 hover:border-white/20"
                              }
                            `}
                          >
                            {isSelected && (
                              <Check className="w-3 h-3 inline mr-1.5" />
                            )}
                            {cat}
                          </button>
                        );
                      })}
                    </div>
                  ) : (
                    <p className="text-sm text-gray-500 italic">
                      No category column detected. Products will be ungrouped.
                    </p>
                  )}
                </div>

                {/* Products */}
                <div className="rounded-2xl border border-white/10 bg-card/40 backdrop-blur-md p-6">
                  <div className="flex items-center gap-2 mb-4">
                    <Package className="w-5 h-5 text-cyan-400" />
                    <h3 className="font-bold text-white">
                      Detected Products
                    </h3>
                    {detectedProdCol && (
                      <span className="text-xs text-cyan-400 font-mono bg-cyan-500/10 px-2 py-0.5 rounded">
                        from &quot;{detectedProdCol}&quot;
                      </span>
                    )}
                  </div>
                  {productsByCategory.size > 0 ? (
                    <div className="space-y-3 max-h-[250px] overflow-y-auto pr-2">
                      {Array.from(productsByCategory.entries())
                        .filter(([cat]) => selectedCategories.includes(cat))
                        .map(([cat, prods]) => (
                          <div key={cat}>
                            <p className="text-xs font-bold text-purple-400 uppercase mb-1.5">
                              {cat}
                            </p>
                            <div className="flex flex-wrap gap-1.5">
                              {prods.slice(0, 12).map((p) => {
                                const sel = selectedProducts.includes(p);
                                return (
                                  <button
                                    key={p}
                                    onClick={() => toggleProduct(p)}
                                    className={`
                                      px-2 py-1 rounded text-xs font-mono transition-all
                                      ${sel
                                        ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                                        : "bg-white/5 text-gray-500 border border-white/5 hover:border-white/15"
                                      }
                                    `}
                                  >
                                    {p}
                                  </button>
                                );
                              })}
                              {prods.length > 12 && (
                                <span className="text-xs text-gray-500 self-center">
                                  +{prods.length - 12} more
                                </span>
                              )}
                            </div>
                          </div>
                        ))}
                    </div>
                  ) : (
                    <p className="text-sm text-gray-500 italic">
                      No product column detected.
                    </p>
                  )}
                </div>
              </div>

              {/* Actions */}
              <div className="flex items-center justify-between">
                <button
                  onClick={() => {
                    setCurrentStep(1);
                    setCsvHeaders([]);
                    setCsvRows([]);
                    setCsvRawText("");
                    setCsvFileName(null);
                  }}
                  className="flex items-center gap-2 text-sm text-gray-400 hover:text-white transition-colors"
                >
                  <ChevronLeft className="w-4 h-4" />
                  Re-upload CSV
                </button>
                <button
                  onClick={confirmDetection}
                  className="px-8 py-3 bg-accent text-black rounded-xl font-bold text-sm flex items-center gap-2 hover:bg-accent-light transition-all shadow-[0_0_20px_rgba(212,255,0,0.2)]"
                >
                  Confirm Selection
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            </motion.div>
          )}

          {/* ─────────── STEP 3: DAY PERIOD SELECTOR ─────────── */}
          {currentStep === 3 && (
            <motion.div
              key="step3"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.35 }}
              className="max-w-2xl mx-auto"
            >
              <div className="rounded-2xl border border-white/10 bg-card/40 backdrop-blur-md p-8 text-center">
                <CalendarDays className="w-12 h-12 text-accent mx-auto mb-4" />
                <h2 className="text-2xl font-bold text-white mb-2">
                  Set Tracking Period
                </h2>
                <p className="text-gray-400 text-sm mb-8">
                  How many days do you want to track your demand insights?
                </p>

                {/* Preset Buttons */}
                <div className="flex flex-wrap justify-center gap-3 mb-6">
                  {DAY_PRESETS.map((d) => (
                    <button
                      key={d}
                      onClick={() => {
                        setTrackingDays(d);
                        setIsCustom(false);
                      }}
                      className={`
                        px-6 py-3 rounded-xl text-sm font-bold transition-all duration-200
                        ${!isCustom && trackingDays === d
                          ? "bg-accent text-black shadow-[0_0_20px_rgba(212,255,0,0.3)] scale-105"
                          : "bg-white/5 text-gray-300 border border-white/10 hover:border-white/25 hover:bg-white/10"
                        }
                      `}
                    >
                      {d} days
                    </button>
                  ))}
                  <button
                    onClick={() => setIsCustom(true)}
                    className={`
                      px-6 py-3 rounded-xl text-sm font-bold transition-all duration-200
                      ${isCustom
                        ? "bg-accent text-black shadow-[0_0_20px_rgba(212,255,0,0.3)] scale-105"
                        : "bg-white/5 text-gray-300 border border-white/10 hover:border-white/25 hover:bg-white/10"
                      }
                    `}
                  >
                    Custom
                  </button>
                </div>

                {/* Custom Input */}
                {isCustom && (
                  <motion.div
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: "auto" }}
                    className="mb-6"
                  >
                    <input
                      type="number"
                      min="1"
                      max="365"
                      value={customDays}
                      onChange={(e) => setCustomDays(e.target.value)}
                      placeholder="Enter number of days..."
                      className="w-48 text-center bg-black/40 border border-white/15 rounded-xl px-4 py-3 text-white font-mono focus:outline-none focus:border-accent/50 transition-colors"
                    />
                  </motion.div>
                )}

                {/* Preview */}
                <div className="bg-white/5 rounded-xl p-4 mb-8 inline-flex items-center gap-3">
                  <Flame className="w-5 h-5 text-orange-400" />
                  <p className="text-sm text-gray-300">
                    Tracking Period:{" "}
                    <strong className="text-white font-mono">
                      {isCustom ? customDays || "—" : trackingDays} days
                    </strong>{" "}
                    starting today
                  </p>
                </div>

                {/* Actions */}
                <div className="flex items-center justify-center gap-4">
                  <button
                    onClick={() => setCurrentStep(2)}
                    className="flex items-center gap-2 text-sm text-gray-400 hover:text-white transition-colors"
                  >
                    <ChevronLeft className="w-4 h-4" />
                    Back
                  </button>
                  <button
                    onClick={startTracking}
                    className="px-10 py-3.5 bg-accent text-black rounded-xl font-bold text-sm flex items-center gap-2 hover:bg-accent-light transition-all shadow-[0_0_20px_rgba(212,255,0,0.3)]"
                  >
                    <Zap className="w-4 h-4" />
                    Start Tracking
                  </button>
                </div>
              </div>
            </motion.div>
          )}

          {/* ─────────── STEP 4: STREAK BOARD + ALERTS ─────────── */}
          {currentStep === 4 && (
            <motion.div
              key="step4"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.35 }}
              className="space-y-6"
            >
              {/* Stats Bar */}
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                {[
                  {
                    label: "Current Streak",
                    value: `${streakStats.currentStreak}`,
                    suffix: "days",
                    icon: Flame,
                    color: "text-orange-400",
                    bgColor: "bg-orange-500/10",
                    borderColor: "border-orange-500/20",
                  },
                  {
                    label: "Longest Streak",
                    value: `${streakStats.longestStreak}`,
                    suffix: "days",
                    icon: TrendingUp,
                    color: "text-accent",
                    bgColor: "bg-accent/10",
                    borderColor: "border-accent/20",
                  },
                  {
                    label: "Completed",
                    value: `${streakStats.completed}`,
                    suffix: `/ ${streakStats.total}`,
                    icon: Check,
                    color: "text-emerald-400",
                    bgColor: "bg-emerald-500/10",
                    borderColor: "border-emerald-500/20",
                  },
                  {
                    label: "Completion",
                    value: `${streakStats.percentage}%`,
                    suffix: "",
                    icon: Target,
                    color: "text-purple-400",
                    bgColor: "bg-purple-500/10",
                    borderColor: "border-purple-500/20",
                  },
                ].map((stat) => (
                  <div
                    key={stat.label}
                    className={`rounded-xl border ${stat.borderColor} ${stat.bgColor} backdrop-blur-md p-4 flex items-center gap-3`}
                  >
                    <div
                      className={`w-10 h-10 rounded-lg ${stat.bgColor} flex items-center justify-center`}
                    >
                      <stat.icon className={`w-5 h-5 ${stat.color}`} />
                    </div>
                    <div>
                      <p className="text-xs text-gray-500 uppercase font-medium">
                        {stat.label}
                      </p>
                      <p className="text-lg font-bold text-white">
                        {stat.value}{" "}
                        <span className="text-xs font-normal text-gray-400">
                          {stat.suffix}
                        </span>
                      </p>
                    </div>
                  </div>
                ))}
              </div>

              {/* Main Content: Streak Grid + Alert Panel */}
              <div className="flex flex-col lg:flex-row gap-6">
                {/* Streak Calendar Grid */}
                <div className="flex-1 rounded-2xl border border-white/10 bg-card/40 backdrop-blur-md p-6">
                  <div className="flex items-center justify-between mb-5">
                    <div className="flex items-center gap-2">
                      <CalendarDays className="w-5 h-5 text-accent" />
                      <h3 className="font-bold text-white">Daily Streak Board</h3>
                    </div>
                    {/* Legend */}
                    <div className="flex items-center gap-3 text-[10px] text-gray-500">
                      <div className="flex items-center gap-1">
                        <div className="w-3 h-3 rounded-sm bg-white/10" />
                        Future
                      </div>
                      <div className="flex items-center gap-1">
                        <div className="w-3 h-3 rounded-sm bg-accent/25" />
                        Pending
                      </div>
                      <div className="flex items-center gap-1">
                        <div className="w-3 h-3 rounded-sm bg-emerald-500" />
                        Done
                      </div>
                      <div className="flex items-center gap-1">
                        <div className="w-3 h-3 rounded-sm bg-rose-500" />
                        Critical
                      </div>
                    </div>
                  </div>

                  {/* Grid */}
                  <div
                    className="grid gap-1.5"
                    style={{
                      gridTemplateColumns: `repeat(${Math.min(
                        trackingDays <= 14 ? 7 : trackingDays <= 60 ? 10 : 15,
                        trackingDays
                      )}, minmax(0, 1fr))`,
                    }}
                  >
                    {Array.from({ length: trackingDays }, (_, i) => {
                      const day = i + 1;
                      const status = dayStatuses.get(day) || "future";
                      const isSelected = selectedDay === day;
                      const isToday = day === 1;

                      const colorMap: Record<DayStatus, string> = {
                        future: "bg-white/8 hover:bg-white/15",
                        pending:
                          "bg-accent/20 hover:bg-accent/35 border-accent/30",
                        completed:
                          "bg-emerald-500/70 hover:bg-emerald-500/90 border-emerald-500/40",
                        critical:
                          "bg-rose-500/50 hover:bg-rose-500/70 border-rose-500/40 animate-pulse",
                      };

                      return (
                        <button
                          key={day}
                          onClick={() =>
                            setSelectedDay(selectedDay === day ? null : day)
                          }
                          title={`Day ${day} — ${status}`}
                          className={`
                            aspect-square rounded-md border text-[10px] font-mono font-bold flex items-center justify-center
                            transition-all duration-200 relative
                            ${colorMap[status]}
                            ${isSelected
                              ? "ring-2 ring-accent ring-offset-1 ring-offset-background scale-110 z-10"
                              : ""
                            }
                            ${isToday
                              ? "shadow-[0_0_10px_rgba(212,255,0,0.3)]"
                              : ""
                            }
                            ${status === "future"
                              ? "border-white/5 text-gray-600"
                              : "text-white"
                            }
                          `}
                        >
                          {day}
                          {status === "completed" && (
                            <Check className="w-2.5 h-2.5 absolute top-0.5 right-0.5" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Alert Panel */}
                <div className="w-full lg:w-[420px] rounded-2xl border border-white/10 bg-card/40 backdrop-blur-md overflow-hidden flex flex-col">
                  <div className="p-4 border-b border-white/10 bg-white/5 flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-accent" />
                    <h3 className="font-bold text-white text-sm">
                      Grok Daily Insight
                    </h3>
                  </div>

                  <div className="flex-1 p-5 overflow-y-auto">
                    {selectedDay !== null && selectedDayAlert ? (
                      <motion.div
                        key={selectedDay}
                        initial={{ opacity: 0, x: 15 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ duration: 0.25 }}
                        className="space-y-5"
                      >
                        {/* Day Header */}
                        <div className="flex items-center justify-between">
                          <h4 className="text-lg font-bold text-white">
                            Day {selectedDay}
                          </h4>
                          <span
                            className={`
                              text-[10px] uppercase font-bold px-2 py-1 rounded
                              ${selectedDayAlert.riskLevel === "High"
                                ? "text-rose-400 bg-rose-500/15"
                                : selectedDayAlert.riskLevel === "Medium"
                                ? "text-amber-400 bg-amber-500/15"
                                : "text-emerald-400 bg-emerald-500/15"
                              }
                            `}
                          >
                            {selectedDayAlert.riskLevel} Risk
                          </span>
                        </div>

                        {/* Title */}
                        <div className="flex items-start gap-3">
                          <div className="w-8 h-8 rounded-lg bg-accent/15 flex items-center justify-center flex-shrink-0 mt-0.5">
                            <Lightbulb className="w-4 h-4 text-accent" />
                          </div>
                          <div>
                            <p className="font-bold text-white text-sm mb-1">
                              {selectedDayAlert.title}
                            </p>
                            <span className="text-[10px] font-mono text-purple-400 bg-purple-500/10 px-1.5 py-0.5 rounded">
                              {selectedDayAlert.categoryFocus}
                            </span>
                          </div>
                        </div>

                        {/* AI Insight */}
                        <div className="bg-white/5 rounded-xl p-4 border border-white/5">
                          <div className="flex items-center gap-1.5 mb-2">
                            <Eye className="w-3.5 h-3.5 text-gray-400" />
                            <span className="text-[10px] uppercase text-gray-500 font-bold">
                              AI Insight
                            </span>
                          </div>
                          <p className="text-sm text-gray-300 leading-relaxed">
                            {selectedDayAlert.insight}
                          </p>
                        </div>

                        {/* Action Items */}
                        <div>
                          <div className="flex items-center gap-1.5 mb-3">
                            <ShieldCheck className="w-3.5 h-3.5 text-gray-400" />
                            <span className="text-[10px] uppercase text-gray-500 font-bold">
                              Action Items
                            </span>
                          </div>
                          <div className="space-y-2">
                            {selectedDayAlert.actions.map((action, i) => (
                              <div
                                key={i}
                                className="flex items-start gap-2.5 text-sm"
                              >
                                <div className="w-5 h-5 rounded bg-white/5 border border-white/10 flex items-center justify-center flex-shrink-0 mt-0.5">
                                  <span className="text-[9px] font-bold text-gray-400">
                                    {i + 1}
                                  </span>
                                </div>
                                <p className="text-gray-300">{action}</p>
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Mark Complete Button */}
                        {dayStatuses.get(selectedDay) !== "completed" && (
                          <button
                            onClick={() => markDayComplete(selectedDay)}
                            className="w-full py-3 rounded-xl bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 font-bold text-sm
                              hover:bg-emerald-500/30 transition-all flex items-center justify-center gap-2"
                          >
                            <Check className="w-4 h-4" />
                            Mark Day {selectedDay} as Complete
                          </button>
                        )}
                        {dayStatuses.get(selectedDay) === "completed" && (
                          <div className="w-full py-3 rounded-xl bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-bold text-sm text-center flex items-center justify-center gap-2">
                            <Check className="w-4 h-4" />
                            Day {selectedDay} Completed ✓
                          </div>
                        )}
                      </motion.div>
                    ) : (
                      <div className="h-full flex flex-col items-center justify-center text-center py-12">
                        <div className="w-16 h-16 rounded-2xl bg-white/5 border border-white/10 flex items-center justify-center mb-4">
                          <CalendarDays className="w-8 h-8 text-gray-600" />
                        </div>
                        <p className="text-gray-500 text-sm font-medium mb-1">
                          Select a day
                        </p>
                        <p className="text-gray-600 text-xs">
                          Click on any day tile to view its Grok AI insight
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* Back to start */}
              <div className="flex items-center gap-4">
                <button
                  onClick={() => {
                    setCurrentStep(1);
                    setCsvHeaders([]);
                    setCsvRows([]);
                    setCsvRawText("");
                    setCsvFileName(null);
                    setDayStatuses(new Map());
                    setAlerts([]);
                    setSelectedDay(null);
                  }}
                  className="flex items-center gap-2 text-sm text-gray-400 hover:text-white transition-colors"
                >
                  <ChevronLeft className="w-4 h-4" />
                  Start Over with New CSV
                </button>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}
