"use client";

import { Sparkles, Code, BookOpen, PenTool, Lightbulb, ArrowUp } from "lucide-react";
import { motion } from "framer-motion";
import { useState } from "react";

export default function ChatbotPage() {
  const [query, setQuery] = useState("");

  const pills = [
    { icon: <Code className="w-4 h-4" />, text: "Simulate Supply Shock" },
    { icon: <BookOpen className="w-4 h-4" />, text: "Evaluate Promo ROI" },
    { icon: <PenTool className="w-4 h-4" />, text: "Draft Restock Plan" },
    { icon: <Lightbulb className="w-4 h-4" />, text: "Demand Anomaly Check" },
  ];

  return (
    <div className="h-full flex flex-col items-center justify-center relative p-6">
      
      {/* Glow Effect */}
      <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[500px] h-[500px] bg-accent/10 rounded-full blur-[150px] pointer-events-none -z-10" />

      <motion.div 
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="w-full max-w-3xl flex flex-col items-center"
      >
        <div className="flex items-center gap-3 mb-8">
          <Sparkles className="w-8 h-8 text-accent" />
          <h1 className="text-4xl md:text-5xl font-semibold tracking-tight text-foreground">Welcome, Nerdkr</h1>
        </div>

        {/* Input Box */}
        <div className="w-full bg-card/80 backdrop-blur-xl border border-border rounded-2xl shadow-2xl overflow-hidden focus-within:ring-2 focus-within:ring-accent/50 transition-all">
          <div className="p-4">
            <textarea 
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Run a scenario: what happens to CA_1 stock if port congestion causes a 20% drop..."
              className="w-full bg-transparent text-foreground placeholder:text-gray-500 resize-none outline-none min-h-[60px] text-lg"
              rows={2}
            />
          </div>
          
          <div className="flex items-center justify-between p-3 border-t border-white/5 bg-black/20">
             <div className="flex items-center gap-2">
                <button className="p-2 hover:bg-white/10 rounded-lg text-gray-400 transition-colors">
                  <span className="text-xl leading-none block">+</span>
                </button>
             </div>
             
             <div className="flex items-center gap-3 text-xs text-gray-500 font-medium">
               <span>ForecastIQ Agent v2.1</span>
               <button 
                  className={`p-2 rounded-xl flex items-center justify-center transition-colors ${query.trim().length > 0 ? 'bg-accent text-black' : 'bg-white/10 text-gray-400'}`}
                  disabled={query.trim().length === 0}
                >
                  <ArrowUp className="w-4 h-4" />
               </button>
             </div>
          </div>
        </div>

        {/* Action Pills */}
        <div className="flex flex-wrap items-center justify-center gap-3 mt-6">
          {pills.map((pill, i) => (
            <button 
              key={i}
              className="flex items-center gap-2 px-4 py-2 rounded-xl border border-border bg-card/50 hover:bg-white/10 text-gray-300 hover:text-white transition-colors text-sm font-medium backdrop-blur-sm"
              onClick={() => setQuery(pill.text)}
            >
              <span className="text-gray-400">{pill.icon}</span>
              {pill.text}
            </button>
          ))}
        </div>

      </motion.div>
    </div>
  );
}
