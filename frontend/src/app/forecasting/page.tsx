"use client";

import { useState } from "react";
import Navbar from "@/components/Navbar";
import { motion, AnimatePresence } from "framer-motion";
import { Target, Activity, BarChart3, PieChart, Play, CheckCircle2 } from "lucide-react";

type ChartType = "line" | "bar" | "pie";

const parameterOptions = [
  { id: "Baseline Sales", color: "var(--color-foreground)", bg: "bg-white/20", borderColor: "border-white/50" },
  { id: "Promo Lift", color: "var(--color-accent)", bg: "bg-accent/20", borderColor: "border-accent" },
  { id: "Weather Impact", color: "#a855f7", bg: "bg-purple-500/20", borderColor: "border-purple-500" }, /* Purple */
  { id: "Competitor Action", color: "#fb7185", bg: "bg-rose-400/20", borderColor: "border-rose-400" }, /* Rose */
  { id: "SNAP Events", color: "#34d399", bg: "bg-emerald-400/20", borderColor: "border-emerald-400" }, /* Emerald */
];

export default function ForecastingPage() {
  const [isForecasting, setIsForecasting] = useState(false);
  const [chartType, setChartType] = useState<ChartType>("line");
  const [activeParams, setActiveParams] = useState<string[]>(["Baseline Sales"]);

  const toggleParam = (id: string) => {
    if (id === "Baseline Sales") return; // Baseline cannot be toggled off
    setActiveParams(prev => 
      prev.includes(id) ? prev.filter(p => p !== id) : [...prev, id]
    );
  };

  const renderDynamicChart = () => {
    const isLine = chartType === "line";
    const isBar = chartType === "bar";
    const isPie = chartType === "pie";

    return (
      <div className="w-full h-full relative flex items-end justify-center pt-8 pb-4 px-4 overflow-hidden rounded-xl border border-white/5 bg-black/40">
        
        {/* Background Grid Lines */}
        <div className="absolute inset-0 flex flex-col justify-between p-4 pointer-events-none opacity-20">
          {[1,2,3,4,5].map(i => <div key={i} className="w-full h-px bg-white/20" />)}
        </div>

        {/* --- LINE CHART --- */}
        {isLine && (
          <svg viewBox="0 0 100 100" className="w-full h-full preserve-aspect-none overflow-visible z-10">
            {activeParams.map((param, index) => {
              const paramDef = parameterOptions.find(p => p.id === param)!;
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

        {/* --- PIE CHART --- */}
        {isPie && (
          <div className="w-full h-full flex items-center justify-center z-10 relative">
            <svg viewBox="0 0 100 100" className="w-[80%] h-[80%]">
               {activeParams.map((param, index, arr) => {
                  const paramDef = parameterOptions.find(p => p.id === param)!;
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
      
      <div className="fixed inset-0 pointer-events-none z-0">
         <div className="absolute top-1/4 left-1/4 w-[500px] h-[500px] bg-accent/5 rounded-full blur-[150px]" />
      </div>

      <main className="flex-1 pt-32 pb-16 px-6 relative z-10 max-w-7xl mx-auto w-full flex flex-col">
        
        <div className="mb-12">
          <h1 className="text-4xl font-bold tracking-tight mb-4 flex items-center gap-3">
            <Target className="w-8 h-8 text-accent" />
            Forecasting Analytics
          </h1>
          <p className="text-gray-400 text-lg max-w-2xl">
            Simulate and interact with the primary variables injecting signal into the forecasting pipeline.
          </p>
        </div>

        <div className="flex-1 bg-card/40 border border-white/10 rounded-2xl p-8 backdrop-blur-sm relative overflow-hidden">
          <AnimatePresence mode="wait">
            {!isForecasting ? (
              <motion.div 
                key="setup"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="max-w-2xl mx-auto space-y-8 py-8"
              >
                  <div className="text-center mb-8">
                    <Target className="w-12 h-12 text-accent mx-auto mb-4" />
                    <h2 className="text-2xl font-bold text-white mb-2">Execute Forecasting Pipeline</h2>
                    <p className="text-gray-400">Select your horizon and models to begin the training and projection sequence.</p>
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
                      Start Forecasting
                    </button>
                  </div>
              </motion.div>
            ) : (
              <motion.div 
                  key="dashboard"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="w-full space-y-6"
              >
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

                  <div className="w-full h-[400px]">
                    {renderDynamicChart()}
                  </div>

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
          </AnimatePresence>
        </div>
      </main>
    </div>
  );
}
