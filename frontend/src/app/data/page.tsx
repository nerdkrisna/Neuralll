"use client";

import { useState } from "react";
import Navbar from "@/components/Navbar";
import { motion, AnimatePresence } from "framer-motion";
import { UploadCloud, Database, Target, Search, FileJson, Loader2, CheckCircle2, ChevronRight, Box, Activity, BarChart3, PieChart, Play } from "lucide-react";

type Tab = "demo" | "upload" | "forecast";
type UploadState = "idle" | "uploading" | "analyzing" | "complete";
type ChartType = "line" | "bar" | "pie";

const mockM5Data = [
  { id: "HOBBIES_1_001_CA_1", dept: "HOBBIES_1", cat: "HOBBIES", store: "CA_1", state: "CA", sales: "23, 15, 18, 22..." },
  { id: "HOUSEHOLD_2_004_TX_2", dept: "HOUSEHOLD_2", cat: "HOUSEHOLD", store: "TX_2", state: "TX", sales: "45, 50, 48, 55..." },
  { id: "FOODS_3_090_WI_3", dept: "FOODS_3", cat: "FOODS", store: "WI_3", state: "WI", sales: "120, 115, 130, 125..." },
  { id: "FOODS_3_120_CA_2", dept: "FOODS_3", cat: "FOODS", store: "CA_2", state: "CA", sales: "88, 92, 85, 90..." },
];

const mockDetectedData = {
  "FOODS": ["FOODS_1_001", "FOODS_1_002", "FOODS_2_001", "FOODS_3_090", "FOODS_3_120"],
  "HOBBIES": ["HOBBIES_1_001", "HOBBIES_1_002", "HOBBIES_2_001"],
  "HOUSEHOLD": ["HOUSEHOLD_1_001", "HOUSEHOLD_2_004", "HOUSEHOLD_2_005"]
};

const parameterOptions = [
  { id: "Baseline Sales", color: "var(--color-foreground)", bg: "bg-white/20", borderColor: "border-white/50" },
  { id: "Promo Lift", color: "var(--color-accent)", bg: "bg-accent/20", borderColor: "border-accent" },
  { id: "Weather Impact", color: "#a855f7", bg: "bg-purple-500/20", borderColor: "border-purple-500" }, /* Purple */
  { id: "Competitor Action", color: "#fb7185", bg: "bg-rose-400/20", borderColor: "border-rose-400" }, /* Rose */
  { id: "SNAP Events", color: "#34d399", bg: "bg-emerald-400/20", borderColor: "border-emerald-400" }, /* Emerald */
];

export default function DataHubPage() {
  const [activeTab, setActiveTab] = useState<Tab>("demo");
  const [uploadState, setUploadState] = useState<UploadState>("idle");
  const [selectedCategory, setSelectedCategory] = useState<string | null>(null);

  // New Forecasting Dashboard State
  const [isForecasting, setIsForecasting] = useState(false);
  const [chartType, setChartType] = useState<ChartType>("line");
  const [activeParams, setActiveParams] = useState<string[]>(["Baseline Sales"]);

  const simulateUpload = () => {
    setUploadState("uploading");
    setTimeout(() => {
      setUploadState("analyzing");
      setTimeout(() => {
        setUploadState("complete");
      }, 2000);
    }, 1500);
  };

  const toggleParam = (id: string) => {
    if (id === "Baseline Sales") return; // Baseline cannot be toggled off
    setActiveParams(prev => 
      prev.includes(id) ? prev.filter(p => p !== id) : [...prev, id]
    );
  };

  // Helper to generate dynamic mock SVGs based on active parameters
  const renderDynamicChart = () => {
    const isLine = chartType === "line";
    const isBar = chartType === "bar";
    const isPie = chartType === "pie";

    // MOCK DATA GENERATION: Calculate a base amplitude that scales up wildly as parameters are added to show impact
    const totalImpact = activeParams.length * 15; 

    return (
      <div className="w-full h-full relative flex items-end justify-center pt-8 pb-4 px-4 overflow-hidden rounded-xl border border-white/5 bg-black/40">
        
        {/* Background Grid Lines */}
        <div className="absolute inset-0 flex flex-col justify-between p-4 pointer-events-none opacity-20">
          {[1,2,3,4,5].map(i => <div key={i} className="w-full h-px bg-white/20" />)}
        </div>

        {/* --- LINE CHART --- */}
        {isLine && (
          <svg viewBox="0 0 100 100" className="w-full h-full preserve-aspect-none overflow-visible z-10">
            {/* Draw a line for every active parameter */}
            {activeParams.map((param, index) => {
              const paramDef = parameterOptions.find(p => p.id === param)!;
              // Math mock to spread lines out vertically
              const baseHeight = 80 - (index * 15);
              return (
                <motion.path 
                  key={param}
                  initial={{ pathLength: 0, opacity: 0 }}
                  animate={{ pathLength: 1, opacity: 1 }}
                  transition={{ duration: 1, ease: "easeInOut" }}
                  d={`M0,${baseHeight} Q20,${baseHeight-15} 40,${baseHeight-5} T80,${baseHeight-20} T100,${baseHeight}`} 
                  fill="none" 
                  stroke={paramDef.color} 
                  strokeWidth="3"
                  className="drop-shadow-[0_0_8px_rgba(255,255,255,0.2)]"
                />
              )
            })}
          </svg>
        )}

        {/* --- BAR CHART --- */}
        {isBar && (
          <div className="w-full h-full flex items-end justify-around gap-2 px-8 z-10">
            {[1, 2, 3, 4, 5, 6].map((barGroup) => (
              <div key={barGroup} className="flex gap-1 h-full items-end w-12 group">
                <AnimatePresence>
                  {activeParams.map((param, i) => {
                    const paramDef = parameterOptions.find(p => p.id === param)!;
                    // Random-ish height mapping for bars
                    const heightVal = Math.max(10, 80 - (i * 12) + (barGroup * 4 * (i % 2 === 0 ? 1 : -1)));
                    return (
                       <motion.div 
                         key={param}
                         initial={{ height: 0, opacity: 0 }}
                         animate={{ height: `${heightVal}%`, opacity: 1 }}
                         exit={{ height: 0, opacity: 0 }}
                         style={{ backgroundColor: paramDef.color }}
                         className="flex-1 rounded-t-sm shadow-[0_0_10px_currentColor]"
                       />
                    )
                  })}
                </AnimatePresence>
              </div>
            ))}
          </div>
        )}

        {/* --- PIE CHART (Abstract Visual Mock) --- */}
        {isPie && (
          <div className="w-full h-full flex items-center justify-center z-10 relative">
            <svg viewBox="0 0 100 100" className="w-[80%] h-[80%]">
               {activeParams.map((param, index, arr) => {
                  const paramDef = parameterOptions.find(p => p.id === param)!;
                  // Extremely rough mock of pie slices via stroke-dasharray
                  const sliceSize = 100 / arr.length;
                  const offset = index * sliceSize;
                  return (
                    <motion.circle
                      key={param}
                      initial={{ strokeDasharray: "0 100" }}
                      animate={{ strokeDasharray: `${sliceSize} 100` }}
                      transition={{ duration: 0.8 }}
                      cx="50" cy="50" r="25"
                      fill="transparent"
                      stroke={paramDef.color}
                      strokeWidth="50"
                      strokeDashoffset={-offset + 25}
                      className="origin-center -rotate-90 drop-shadow-[0_0_15px_currentColor]"
                    />
                  );
               })}
            </svg>
            <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-24 h-24 bg-black/80 rounded-full border border-white/10 backdrop-blur-md flex items-center justify-center text-center">
               <span className="text-white font-bold text-sm">Combined<br/>Impact</span>
            </div>
          </div>
        )}

      </div>
    );
  };

  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col font-sans">
      <Navbar />
      
      {/* Abstract Background */}
      <div className="fixed inset-0 pointer-events-none z-0">
         <div className="absolute top-1/4 left-1/4 w-[500px] h-[500px] bg-accent/5 rounded-full blur-[150px]" />
      </div>

      <main className="flex-1 pt-32 pb-16 px-6 relative z-10 max-w-7xl mx-auto w-full flex flex-col">
        
        {/* Header */}
        <div className="mb-12">
          <h1 className="text-4xl font-bold tracking-tight mb-4 flex items-center gap-3">
            <Database className="w-8 h-8 text-accent" />
            Data Architecture Hub
          </h1>
          <p className="text-gray-400 text-lg max-w-2xl">
            Ingest, inspect, and route massive supply chain datasets through the ForecastIQ pipeline.
          </p>
        </div>

        {/* Tab Navigation */}
        <div className="flex p-1 bg-white/5 border border-white/10 rounded-xl mb-8 w-fit backdrop-blur-md">
          <button 
            onClick={() => { setActiveTab("demo"); setIsForecasting(false); }}
            className={`px-6 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'demo' ? 'bg-accent text-black shadow-lg' : 'text-gray-400 hover:text-white'}`}
          >
            1. View / Demo M5
          </button>
          <button 
            onClick={() => { setActiveTab("upload"); setIsForecasting(false); }}
            className={`px-6 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'upload' ? 'bg-accent text-black shadow-lg' : 'text-gray-400 hover:text-white'}`}
          >
            2. Standard Upload
          </button>
          <button 
            onClick={() => setActiveTab("forecast")}
            className={`px-6 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'forecast' ? 'bg-accent text-black shadow-lg' : 'text-gray-400 hover:text-white'}`}
          >
            3. Forecasting Setup
          </button>
        </div>

        {/* Tab Content Container */}
        <div className="flex-1 bg-card/40 border border-white/10 rounded-2xl p-8 backdrop-blur-sm relative overflow-hidden">
          
          <AnimatePresence mode="wait">
            
            {/* VIEW DEMO TAB */}
            {activeTab === "demo" && (
              <motion.div 
                key="demo"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-6"
              >
                <div className="flex items-center justify-between border-b border-white/10 pb-6">
                   <div>
                     <h2 className="text-xl font-bold text-white mb-1">Standard M5 Dataset</h2>
                     <p className="text-sm text-gray-400">Previewing embedded Walmart hierarchy records.</p>
                   </div>
                   <div className="px-3 py-1 rounded-full border border-accent/30 bg-accent/10 text-accent text-xs font-mono">
                     30,490 Records Embedded
                   </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm text-gray-300">
                    <thead className="text-xs uppercase bg-white/5 text-gray-400 border-b border-white/10">
                      <tr>
                        <th className="px-4 py-3 rounded-tl-lg">Item ID</th>
                        <th className="px-4 py-3">Category</th>
                        <th className="px-4 py-3">Store</th>
                        <th className="px-4 py-3">State</th>
                        <th className="px-4 py-3 rounded-tr-lg">Historical Trajectory (d_1 - d_28)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {mockM5Data.map((row, idx) => (
                        <tr key={idx} className="border-b border-white/5 hover:bg-white/5 transition-colors">
                          <td className="px-4 py-3 font-mono text-accent-light">{row.id}</td>
                          <td className="px-4 py-3">{row.cat}</td>
                          <td className="px-4 py-3">{row.store}</td>
                          <td className="px-4 py-3">{row.state}</td>
                          <td className="px-4 py-3 text-gray-500 font-mono">{row.sales}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </motion.div>
            )}

            {/* UPLOAD TAB */}
            {activeTab === "upload" && (
              <motion.div 
                key="upload"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-8"
              >
                
                {/* Upload Zone */}
                {uploadState === "idle" && (
                  <div 
                    onClick={simulateUpload}
                    className="w-full h-64 border-2 border-dashed border-white/20 rounded-2xl flex flex-col items-center justify-center cursor-pointer hover:border-accent hover:bg-white/5 transition-all group"
                  >
                    <UploadCloud className="w-12 h-12 text-gray-500 group-hover:text-accent mb-4 transition-colors" />
                    <h3 className="text-lg font-medium text-white mb-2">Click or Drag & Drop custom CSV/Parquet</h3>
                    <p className="text-sm text-gray-400">ForecastIQ will auto-detect hierarchical relationships.</p>
                  </div>
                )}

                {/* Uploading / Analyzing State */}
                {(uploadState === "uploading" || uploadState === "analyzing") && (
                  <div className="w-full h-64 flex flex-col items-center justify-center space-y-6">
                    <Loader2 className="w-10 h-10 text-accent animate-spin" />
                    <div className="text-center">
                      <p className="text-lg font-medium text-white">
                        {uploadState === "uploading" ? "Uploading Dataset..." : "Extracting Schema & Categorizing..."}
                      </p>
                      <p className="text-sm text-gray-400 mt-2">
                        {uploadState === "uploading" ? "Transferring 1.2GB..." : "Mapping item -> category -> store structures"}
                      </p>
                    </div>
                  </div>
                )}

                {/* Complete / Extracted State */}
                {uploadState === "complete" && (
                  <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-8">
                     <div className="flex items-center gap-3 p-4 bg-green-500/10 border border-green-500/20 rounded-xl text-green-400">
                        <CheckCircle2 className="w-5 h-5" />
                        <span>Data successfully extracted and categorized.</span>
                     </div>

                     <div className="grid md:grid-cols-2 gap-8 h-[400px]">
                        {/* Categories List */}
                        <div className="border border-white/10 rounded-xl overflow-hidden flex flex-col bg-black/20">
                          <div className="p-4 border-b border-white/10 bg-white/5">
                            <h3 className="font-semibold text-white text-sm uppercase tracking-wider">Detected Categories</h3>
                          </div>
                          <div className="flex-1 overflow-y-auto p-2 space-y-1">
                            {Object.keys(mockDetectedData).map(cat => (
                              <button 
                                key={cat}
                                onClick={() => setSelectedCategory(cat)}
                                className={`w-full flex items-center justify-between p-3 rounded-lg text-sm transition-all ${selectedCategory === cat ? 'bg-accent/20 border border-accent/50 text-accent-light' : 'hover:bg-white/5 text-gray-300'}`}
                              >
                                <span className="flex items-center gap-2"><Box className="w-4 h-4" />{cat}</span>
                                <ChevronRight className={`w-4 h-4 ${selectedCategory === cat ? 'text-accent' : 'text-gray-600'}`} />
                              </button>
                            ))}
                          </div>
                        </div>

                        {/* Products List */}
                        <div className="border border-white/10 rounded-xl overflow-hidden flex flex-col bg-black/20">
                          <div className="p-4 border-b border-white/10 bg-white/5">
                            <h3 className="font-semibold text-white text-sm uppercase tracking-wider">
                              {selectedCategory ? `Products in ${selectedCategory}` : 'Select a Category'}
                            </h3>
                          </div>
                          <div className="flex-1 overflow-y-auto p-4">
                            {!selectedCategory ? (
                              <div className="h-full flex items-center justify-center text-sm text-gray-500">
                                Waiting for selection...
                              </div>
                            ) : (
                              <ul className="space-y-3">
                                {mockDetectedData[selectedCategory as keyof typeof mockDetectedData].map(prod => (
                                  <li key={prod} className="flex items-center gap-3 text-sm text-gray-300 p-2 border-b border-white/5">
                                    <FileJson className="w-4 h-4 text-accent/50" />
                                    {prod}
                                  </li>
                                ))}
                              </ul>
                            )}
                          </div>
                        </div>
                     </div>
                  </motion.div>
                )}

              </motion.div>
            )}

            {/* FORECAST TAB - DYNAMIC STATE */}
            {activeTab === "forecast" && (
              <motion.div 
                key="forecast"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="w-full"
              >
                 {!isForecasting ? (
                   /* -- SETUP PHASE -- */
                   <div className="max-w-2xl mx-auto space-y-8 py-8">
                     <div className="text-center mb-8">
                       <Target className="w-12 h-12 text-accent mx-auto mb-4" />
                       <h2 className="text-2xl font-bold text-white mb-2">Execute Forecasting Pipeline</h2>
                       <p className="text-gray-400">The data is verified. Select your horizon and models to begin the training and projection sequence.</p>
                     </div>
    
                     <div className="space-y-6">
                       <div className="p-5 border border-white/10 rounded-xl bg-white/5">
                          <label className="block text-sm font-semibold text-white mb-3">Forecast Horizon (Days)</label>
                          <input type="range" min="7" max="56" defaultValue="28" className="w-full accent-accent mb-2" />
                          <div className="flex justify-between text-xs text-gray-500 font-mono">
                            <span>7d</span>
                            <span className="text-accent">28d (Standard)</span>
                            <span>56d</span>
                          </div>
                       </div>
    
                       <div className="p-5 border border-white/10 rounded-xl bg-white/5">
                          <label className="block text-sm font-semibold text-white mb-3">Target Models</label>
                          <div className="space-y-2">
                            <label className="flex items-center gap-3 p-3 rounded-lg border border-accent/30 bg-accent/5 cursor-pointer">
                              <input type="checkbox" defaultChecked className="accent-accent" />
                              <span className="text-sm font-medium text-white">LightGBM Pipeline (Fast)</span>
                            </label>
                            <label className="flex items-center gap-3 p-3 rounded-lg border border-white/10 hover:bg-white/5 cursor-pointer">
                              <input type="checkbox" defaultChecked className="accent-accent" />
                              <span className="text-sm font-medium text-white">N-BEATS Deep Learning</span>
                            </label>
                          </div>
                       </div>
    
                       <button 
                         onClick={() => setIsForecasting(true)}
                         className="w-full py-4 bg-accent text-black font-bold rounded-xl hover:bg-[#bce600] transition-colors shadow-[0_0_20px_rgba(212,255,0,0.3)] flex items-center justify-center gap-2"
                       >
                         <Play className="w-5 h-5 fill-black" />
                         Initialize Pipeline
                       </button>
                     </div>
                   </div>
                 ) : (
                   /* -- DASHBOARD PHASE -- */
                   <motion.div 
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      className="w-full space-y-6"
                   >
                      {/* Top Horizontal Layout: Carousel Toggles */}
                      <div className="flex items-center justify-between border-b border-white/10 pb-4">
                        <div>
                           <h2 className="text-2xl font-bold text-white">Model Parameters Impact Analysis</h2>
                           <p className="text-sm text-gray-400">Toggle underlying variables to see how the model calculates isolated impact visually.</p>
                        </div>
                        <div className="flex bg-black/40 border border-white/10 p-1 rounded-xl">
                          <button 
                            onClick={() => setChartType("line")}
                            className={`p-2 rounded-lg flex items-center gap-2 transition-colors ${chartType === 'line' ? 'bg-white/10 text-white' : 'text-gray-500 hover:text-white'}`}
                          >
                            <Activity className="w-5 h-5" /> <span className="text-sm font-medium pr-2">Line</span>
                          </button>
                          <button 
                            onClick={() => setChartType("bar")}
                            className={`p-2 rounded-lg flex items-center gap-2 transition-colors ${chartType === 'bar' ? 'bg-white/10 text-white' : 'text-gray-500 hover:text-white'}`}
                          >
                            <BarChart3 className="w-5 h-5" /> <span className="text-sm font-medium pr-2">Bar</span>
                          </button>
                          <button 
                            onClick={() => setChartType("pie")}
                            className={`p-2 rounded-lg flex items-center gap-2 transition-colors ${chartType === 'pie' ? 'bg-white/10 text-white' : 'text-gray-500 hover:text-white'}`}
                          >
                            <PieChart className="w-5 h-5" /> <span className="text-sm font-medium pr-2">Pie</span>
                          </button>
                        </div>
                      </div>

                      {/* Main Chart Rendering Area */}
                      <div className="w-full h-[400px]">
                        {renderDynamicChart()}
                      </div>

                      {/* Bottom Toggle Grid */}
                      <div className="grid grid-cols-2 md:grid-cols-5 gap-3 pt-6 border-t border-white/10">
                        {parameterOptions.map((param) => {
                          const isActive = activeParams.includes(param.id);
                          return (
                            <button
                              key={param.id}
                              onClick={() => toggleParam(param.id)}
                              className={`
                                relative p-4 rounded-xl text-left transition-all duration-300 border
                                ${isActive ? `border-[${param.color}] shadow-[0_0_15px_currentColor] bg-white/5` : 'border-white/5 bg-black/40 text-gray-500 hover:border-white/20'}
                              `}
                              style={{ 
                                borderColor: isActive ? param.color : '',
                                color: isActive ? param.color : ''
                              }}
                            >
                               <div className="flex items-center justify-between mb-2">
                                  <div className={`w-3 h-3 rounded-full ${isActive ? 'shadow-[0_0_10px_currentColor]' : 'bg-gray-700'}`} style={{ backgroundColor: isActive ? param.color : '' }} />
                                  {isActive && <CheckCircle2 className="w-4 h-4" />}
                               </div>
                               <span className="block text-sm font-semibold text-white/90">{param.id}</span>
                               <span className="text-xs mt-1 block opacity-80">Toggle Graph Layer</span>
                            </button>
                          );
                        })}
                      </div>

                   </motion.div>
                 )}
              </motion.div>
            )}

          </AnimatePresence>
        </div>
      </main>
    </div>
  );
}
