"use client";
import Navbar from "@/components/Navbar";
import Link from "next/link";
import { motion, useScroll, useTransform, useMotionValue, useSpring, AnimatePresence } from "framer-motion";
import { useEffect, useRef } from "react";
import { ArrowRight, Bot, Database, BarChart3, LineChart, Target, Zap, Activity, Box, Search, ShieldCheck, Globe, Mail, Share2 } from "lucide-react";
import ForecastIQLogo from "@/components/Logo";

const DigitalGrain = () => (
  <div className="fixed inset-0 pointer-events-none z-[99] opacity-[0.03] contrast-150 brightness-150" style={{ backgroundImage: `url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noiseFilter'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.65' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noiseFilter)'/%3E%3C/svg%3E")` }} />
);

const CursorGlow = () => {
  const mouseX = useMotionValue(0);
  const mouseY = useMotionValue(0);

  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      mouseX.set(e.clientX);
      mouseY.set(e.clientY);
    };
    window.addEventListener("mousemove", handleMouseMove);
    return () => window.removeEventListener("mousemove", handleMouseMove);
  }, [mouseX, mouseY]);

  const springX = useSpring(mouseX, { damping: 50, stiffness: 400 });
  const springY = useSpring(mouseY, { damping: 50, stiffness: 400 });

  return (
    <motion.div
      className="fixed inset-0 pointer-events-none z-0"
      style={{
        background: useTransform(
          [springX, springY],
          ([x, y]) => `radial-gradient(circle 400px at ${x}px ${y}px, rgba(212, 255, 0, 0.07), transparent 80%)`
        ),
      }}
    />
  );
};

const ReactiveCard = ({ children, className = "" }: { children: React.ReactNode; className?: string }) => {
  const mouseX = useMotionValue(0);
  const mouseY = useMotionValue(0);
  const cardRef = useRef<HTMLDivElement>(null);

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!cardRef.current) return;
    const { left, top } = cardRef.current.getBoundingClientRect();
    mouseX.set(e.clientX - left);
    mouseY.set(e.clientY - top);
  };

  return (
    <div
      ref={cardRef}
      onMouseMove={handleMouseMove}
      className={`relative group overflow-hidden ${className}`}
    >
      <motion.div
        className="absolute inset-0 z-0 pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity duration-500"
        style={{
          background: useTransform(
            [mouseX, mouseY],
            ([x, y]) => `radial-gradient(circle 200px at ${x}px ${y}px, rgba(212, 255, 0, 0.1), transparent 80%)`
          ),
        }}
      />
      <div className="relative z-10 h-full">{children}</div>
    </div>
  );
};

const BlurRevealText = ({ text, className = "", delay = 0 }: { text: string; className?: string; delay?: number }) => {
  const characters = text.split("");
  
  const container: any = {
    hidden: { opacity: 0 },
    visible: (i: number = 1) => ({
      opacity: 1,
      transition: { staggerChildren: 0.03, delayChildren: delay * i },
    }),
  };

  const child: any = {
    visible: {
      opacity: 1,
      y: 0,
      filter: "blur(0px)",
      transition: {
        type: "spring",
        damping: 12,
        stagger: 0.1,
      },
    },
    hidden: {
      opacity: 0,
      y: 20,
      filter: "blur(10px)",
    },
  };

  return (
    <motion.div
      style={{ display: "flex", flexWrap: "wrap", justifyContent: "center" }}
      variants={container}
      initial="hidden"
      whileInView="visible"
      viewport={{ once: true }}
      className={className}
    >
      {characters.map((char, index) => (
        <motion.span variants={child} key={index} style={{ display: "inline-block" }}>
          {char === " " ? "\u00A0" : char}
        </motion.span>
      ))}
    </motion.div>
  );
};

export default function Home() {
  const { scrollYProgress } = useScroll();
  const opacity = useTransform(scrollYProgress, [0, 0.1], [1, 0]);
  const scale = useTransform(scrollYProgress, [0, 0.1], [1, 0.95]);

  const fadeInUp: any = {
    hidden: { opacity: 0, y: 30 },
    visible: { 
      opacity: 1, 
      y: 0, 
      transition: { duration: 0.6, ease: "easeOut" } 
    }
  };

  const staggerContainer: any = {
    hidden: { opacity: 0 },
    visible: {
      opacity: 1,
      transition: {
        staggerChildren: 0.2
      }
    }
  };

  return (
    <div className="bg-background min-h-screen text-foreground selection:bg-accent selection:text-foreground relative overflow-x-hidden">
      <Navbar />
      <DigitalGrain />
      <CursorGlow />

      {/* Grid Pattern Background - Parallax effect */}
      <motion.div 
        style={{ y: useTransform(scrollYProgress, [0, 1], [0, 200]) }}
        className="fixed inset-0 z-0 pointer-events-none bg-[linear-gradient(to_right,#80808012_1px,transparent_1px),linear-gradient(to_bottom,#80808012_1px,transparent_1px)] bg-[size:32px_32px]" 
      />

      <main className="relative z-10">
        {/* HERO SECTION */}
        <section className="relative min-h-screen flex items-center justify-center pt-20 overflow-hidden">
          {/* Neon Glow */}
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[600px] bg-accent/20 rounded-full blur-[120px] pointer-events-none" />
          
          <motion.div 
            style={{ opacity, scale }}
            className="max-w-5xl mx-auto px-6 text-center"
          >
            <motion.div 
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.1 }}
              className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-border bg-foreground/5 backdrop-blur-md mb-8 text-sm text-gray-300"
            >
              <Zap className="w-4 h-4 text-accent" />
              <span>Next-Gen Supply Chain Intelligence</span>
            </motion.div>

            <BlurRevealText 
              text="Predict Demand. Master Resilience."
              className="text-6xl md:text-8xl font-bold tracking-tight mb-8"
              delay={0.2}
            />

            <motion.p 
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.3 }}
              className="text-lg md:text-xl text-gray-400 max-w-2xl mx-auto mb-12"
            >
              ForecastIQ uses world-class AI ensemble models (LightGBM, N-BEATS, Prophet) to deliver extreme predictive accuracy for complex supply chains.
            </motion.p>

            <motion.div 
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.4 }}
              className="flex flex-col sm:flex-row items-center justify-center gap-4"
            >
              <Link href="/chatbot" className="px-8 py-4 bg-foreground text-background rounded-full font-semibold hover:opacity-80 transition-opacity flex items-center gap-2">
                Explore the Platform <ArrowRight className="w-4 h-4" />
              </Link>
              <button className="px-8 py-4 bg-foreground/5 border border-border text-foreground rounded-full font-semibold hover:bg-foreground/10 backdrop-blur-md transition-colors">
                View Architecture
              </button>
            </motion.div>
          </motion.div>
        </section>

        {/* CHATBOT SECTION */}
        <section id="chatbot" className="py-32 relative">
          <motion.div 
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true, margin: "-100px" }}
            variants={fadeInUp}
            className="max-w-6xl mx-auto px-6"
          >
            <div className="text-center mb-16">
              <BlurRevealText 
                text="Command the AI" 
                className="text-4xl md:text-5xl font-bold mb-4" 
              />
              <p className="text-gray-400 max-w-2xl mx-auto text-lg">Interact with your data fluidly using the built-in, Groq-powered AI orchestrator.</p>
            </div>
            
            <motion.div 
              variants={fadeInUp}
              className="relative mx-auto max-w-4xl rounded-2xl bg-black/40 dark:bg-black/40 border border-border backdrop-blur-xl p-6 shadow-2xl"
            >
              <div className="flex items-center gap-4 border-b border-border pb-4 mb-6">
                <div className="w-3 h-3 rounded-full bg-red-500" />
                <div className="w-3 h-3 rounded-full bg-yellow-500" />
                <div className="w-3 h-3 rounded-full bg-green-500" />
                <span className="text-sm text-gray-500 ml-4">Agent Terminal</span>
              </div>
              
              <div className="space-y-6">
                <div className="flex gap-4">
                  <div className="w-8 h-8 rounded-full bg-accent/20 flex items-center justify-center shrink-0">
                    <span className="text-xs">You</span>
                  </div>
                  <div className="bg-foreground/5 border border-border p-4 rounded-2xl rounded-tl-sm w-full">
                    <p className="text-sm text-gray-300">Run a scenario: what happens to our CA_1 store safety stock if port congestion causes a 20% supply drop next week?</p>
                  </div>
                </div>
                
                <div className="flex gap-4">
                  <div className="w-8 h-8 rounded-full bg-accent/20 flex items-center justify-center shrink-0">
                    <Bot className="w-4 h-4 text-accent" />
                  </div>
                  <div className="bg-accent/10 border border-accent/20 p-4 rounded-2xl rounded-tl-sm w-full">
                    <p className="text-sm text-gray-300 mb-4">Executing supply shock scenario model for CA_1, FOODS...</p>
                    <div className="h-2 w-full bg-black/50 rounded-full overflow-hidden">
                      <motion.div 
                        initial={{ width: 0 }}
                        whileInView={{ width: "100%" }}
                        transition={{ duration: 1.5, ease: "easeInOut" }}
                        className="h-full bg-accent"
                      />
                    </div>
                    <p className="text-sm font-medium text-foreground mt-4">Simulation complete. Safety stock threshold increased by 420 units. Risk: HIGH.</p>
                  </div>
                </div>
              </div>
              
              <div className="mt-6 flex gap-2">
                <input type="text" placeholder="Type a command..." className="flex-1 bg-foreground/5 border border-border rounded-xl px-4 py-3 text-sm focus:outline-none focus:border-accent/50" disabled />
                <Link href="/chatbot" className="bg-foreground text-background p-3 rounded-xl hover:opacity-80 transition-opacity flex items-center justify-center">
                  <ArrowRight className="w-5 h-5" />
                </Link>
              </div>
            </motion.div>
          </motion.div>
        </section>

        {/* DATA SECTION */}
        <section id="data" className="py-32 relative bg-black/40 dark:bg-black/40 border-y border-border">
          <div className="max-w-7xl mx-auto px-6">
            <motion.div 
              initial="hidden"
              whileInView="visible"
              viewport={{ once: true, margin: "-100px" }}
              variants={staggerContainer}
              className="grid md:grid-cols-2 gap-16 items-center"
            >
              <motion.div variants={fadeInUp}>
                <BlurRevealText 
                  text="Massive scale. Sub-second speed." 
                  className="text-4xl md:text-5xl font-bold mb-6 text-left !justify-start" 
                />
                <p className="text-gray-400 text-lg mb-8">
                  Ingesting millions of transactional paths from M5 Walmart data. Merged interactively with live external signals inside a powerhouse DuckDB warehouse.
                </p>
                <div className="grid grid-cols-2 gap-4">
                  <ReactiveCard className="p-4 rounded-xl border border-border bg-foreground/5 backdrop-blur-sm">
                    <Database className="w-6 h-6 text-accent mb-3" />
                    <h3 className="text-foreground font-semibold mb-1">DuckDB Engine</h3>
                    <p className="text-xs text-gray-400">Blazing fast analytical queries on billion-row datasets.</p>
                  </ReactiveCard>
                  <ReactiveCard className="p-4 rounded-xl border border-border bg-foreground/5 backdrop-blur-sm">
                    <Activity className="w-6 h-6 text-accent mb-3" />
                    <h3 className="text-foreground font-semibold mb-1">External Signals</h3>
                    <p className="text-xs text-gray-400">CPI, Fuel, Weather, Trends integrated natively.</p>
                  </ReactiveCard>
                </div>
                <Link href="/data" className="inline-flex mt-8 px-6 py-3 bg-foreground/10 hover:bg-white/20 text-foreground rounded-lg font-medium transition-colors border border-border items-center gap-2">
                  Launch Data Hub <ArrowRight className="w-4 h-4" />
                </Link>
              </motion.div>
              
              {/* Bento Grid Visual */}
              <motion.div variants={staggerContainer} className="grid grid-cols-2 gap-4">
                <motion.div variants={fadeInUp} className="col-span-2 h-40 bg-gradient-to-br from-accent/20 to-transparent rounded-2xl border border-border p-6 flex flex-col justify-between group overflow-hidden relative">
                  <div className="absolute inset-0 bg-accent/20 opacity-0 group-hover:opacity-100 transition-opacity blur-2xl" />
                  <span className="text-xs font-mono text-accent-light relative z-10">RAW.CSV → PARQUET</span>
                  <div className="text-3xl font-bold text-foreground relative z-10">58.3M<span className="text-lg text-gray-400 ml-2">Rows Processed</span></div>
                </motion.div>
                <motion.div variants={fadeInUp} className="h-48 bg-foreground/5 rounded-2xl border border-border p-6 flex flex-col justify-center items-center text-center">
                  <Search className="w-8 h-8 text-gray-400 mb-3" />
                  <span className="text-foreground font-medium">Feature Engineering</span>
                  <span className="text-xs text-gray-500 mt-1">50+ variables</span>
                </motion.div>
                <motion.div variants={fadeInUp} className="h-48 bg-foreground/5 rounded-2xl border border-border p-6 flex flex-col justify-center items-center text-center">
                  <ShieldCheck className="w-8 h-8 text-gray-400 mb-3" />
                  <span className="text-foreground font-medium">Data Validation</span>
                  <span className="text-xs text-gray-500 mt-1">Zero leak guarantee</span>
                </motion.div>
              </motion.div>
            </motion.div>
          </div>
        </section>

        {/* PROCESS SECTION */}
        <section id="process" className="py-32">
          <motion.div 
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true, margin: "-100px" }}
            variants={staggerContainer}
            className="max-w-6xl mx-auto px-6 text-center"
          >
             <BlurRevealText 
               text="Pipeline Architecture" 
               className="text-4xl md:text-5xl font-bold mb-4" 
             />
             <motion.p variants={fadeInUp} className="text-gray-400 max-w-2xl mx-auto text-lg mb-16">An ensemble of elite forecasting models evaluated by deep backtesting parameters.</motion.p>
             
             <div className="flex flex-col md:flex-row items-center justify-center gap-4 md:gap-8 relative">
               {/* Line connectors */}
               <div className="hidden md:block absolute top-1/2 left-0 right-0 h-px bg-foreground/10 -z-10" />
               
               {[
                 { step: "1", title: "LightGBM", desc: "Global quantile targeting" },
                 { step: "2", title: "N-BEATS", desc: "Deep neural networks" },
                 { step: "3", title: "Prophet", desc: "Time-series decomposition" },
                 { step: "4", title: "MinT", desc: "Hierarchical reconciliation" }
               ].map((item, i) => (
                 <motion.div 
                    variants={fadeInUp}
                    key={item.step} 
                    className="bg-card border border-border p-6 rounded-2xl w-full md:w-64 text-left"
                  >
                   <div className="text-accent text-sm font-bold mb-4 flex items-center justify-center w-8 h-8 bg-accent/10 rounded-full">{item.step}</div>
                   <h3 className="text-lg font-bold text-foreground mb-2">{item.title}</h3>
                   <p className="text-sm text-gray-400">{item.desc}</p>
                 </motion.div>
               ))}
             </div>
          </motion.div>
        </section>

        {/* FORECASTING & PLANNING SECTION */}
        <section id="forecasting" className="py-32 relative bg-black/40 dark:bg-black/40 border-t border-border">
          <div className="max-w-7xl mx-auto px-6">
            <motion.div 
              initial="hidden"
              whileInView="visible"
              viewport={{ once: true, margin: "-100px" }}
              variants={staggerContainer}
              className="grid lg:grid-cols-2 gap-16"
            >
              
              <motion.div variants={staggerContainer} className="space-y-8">
                <motion.div variants={fadeInUp}>
                  <BlurRevealText 
                    text="Forecasting & Planning" 
                    className="text-4xl md:text-5xl font-bold mb-6" 
                  />
                  <p className="text-gray-400 text-lg">
                    Visualize advanced P10, P50, and P90 confidence intervals. Run on-the-fly scenario simulations seamlessly.
                  </p>
                </motion.div>
                
                <div className="space-y-4">
                  <ReactiveCard className="p-6 rounded-2xl border border-border bg-foreground/5 backdrop-blur-sm">
                    <LineChart className="w-6 h-6 text-accent mb-3" />
                    <h3 className="text-xl font-bold text-foreground mb-2">Quantile Visibility</h3>
                    <p className="text-sm text-gray-400">See EXACTLY what the extremes look like, not just the median path. Mitigate risk proactively.</p>
                  </ReactiveCard>
                  
                  <ReactiveCard className="p-6 rounded-2xl border border-border bg-foreground/5 backdrop-blur-sm">
                    <Box className="w-6 h-6 text-accent mb-3" />
                    <h3 className="text-xl font-bold text-foreground mb-2">Scenario Sandbox</h3>
                    <p className="text-sm text-gray-400">Inject competitor promos, price elasticity shocks, or supply shortages directly into the forecast timeline.</p>
                  </ReactiveCard>
                </div>
                
                <Link href="/forecasting" className="inline-flex mt-8 px-6 py-3 bg-foreground/10 hover:bg-white/20 text-foreground rounded-lg font-medium transition-colors border border-border items-center gap-2">
                  Launch Analytics Sandbox <ArrowRight className="w-4 h-4" />
                </Link>
              </motion.div>

              {/* Mock Chart Area */}
              <motion.div variants={fadeInUp} id="planning" className="relative group">
                 <div className="absolute inset-0 bg-accent/10 blur-[100px] pointer-events-none" />
                 <div className="relative bg-background border border-border rounded-2xl p-6 h-full flex flex-col">
                   <div className="flex justify-between items-center border-b border-border pb-4 mb-6">
                     <span className="font-semibold">Demand Projection: CA_1</span>
                     <div className="flex gap-2">
                       <span className="px-3 py-1 bg-foreground/10 rounded-md text-xs">P90</span>
                       <span className="px-3 py-1 bg-accent/20 text-accent rounded-md text-xs">P50</span>
                       <span className="px-3 py-1 bg-foreground/10 rounded-md text-xs">P10</span>
                     </div>
                   </div>
                   
                   <div className="flex-1 relative border-l border-b border-white/20 flex items-end ml-4 mb-4">
                     {/* Faked Chart lines using div heights */}
                     <div className="absolute inset-0 flex items-end">
                       <svg viewBox="0 0 100 100" className="w-full h-full preserve-aspect-none overflow-visible">
                         {/* P90 */}
                         <path d="M0,60 Q20,30 40,50 T80,20 T100,10" fill="none" stroke="rgba(255,255,255,0.1)" strokeWidth="2" />
                         {/* P50 */}
                         <path d="M0,70 Q20,50 40,65 T80,45 T100,30" fill="none" stroke="var(--color-accent)" strokeWidth="3" />
                         {/* P10 */}
                         <path d="M0,80 Q20,70 40,80 T80,65 T100,60" fill="none" stroke="rgba(255,255,255,0.1)" strokeWidth="2" />
                         
                         {/* Confidence Band Shading */}
                         <path d="M0,60 Q20,30 40,50 T80,20 T100,10 L100,60 T80,65 T40,80 Q20,70 0,80 Z" fill="var(--color-accent)" fillOpacity="0.1" />
                       </svg>
                     </div>
                   </div>
                   
                   <div className="flex gap-4">
                     <div className="flex-1 bg-foreground/5 rounded-lg p-3 text-center">
                       <span className="text-xs text-gray-500 block">WMAPE</span>
                       <span className="font-bold">0.18</span>
                     </div>
                     <div className="flex-1 bg-foreground/5 rounded-lg p-3 text-center">
                       <span className="text-xs text-gray-500 block">Calibration</span>
                       <span className="font-bold">82%</span>
                     </div>
                     <div className="flex-1 bg-foreground/5 rounded-lg p-3 text-center">
                       <span className="text-xs text-gray-500 block">Coherence</span>
                       <span className="font-bold text-accent">0.001</span>
                     </div>
                   </div>
                 </div>
              </motion.div>

            </motion.div>
          </div>
        </section>

        {/* HIGH-END FOOTER */}
        <motion.footer 
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true }}
          variants={fadeInUp}
          className="border-t border-border bg-background pt-20 pb-10 mt-32 relative z-20"
        >
          <div className="max-w-7xl mx-auto px-6">
            <div className="grid grid-cols-1 md:grid-cols-4 gap-12 mb-16">
              
              <div className="col-span-1 md:col-span-2">
                <Link href="/" className="flex items-center gap-3 mb-6 group cursor-pointer w-fit">
                  <ForecastIQLogo size={42} className="transition-transform duration-300 group-hover:scale-110" />
                  <span className="font-bold tracking-tight text-foreground text-2xl">Forecast<span className="text-accent">IQ</span></span>
                </Link>
                <p className="text-gray-400 text-sm max-w-sm mb-8 leading-relaxed">
                  The ultimate enterprise supply chain intelligence engine. Unifying deep learning, probabilistic backtesting, and prescriptive planning into a single platform.
                </p>
                <div className="flex items-center gap-4">
                  <a href="#" className="w-10 h-10 rounded-full bg-foreground/5 border border-border flex items-center justify-center text-gray-400 hover:text-foreground hover:border-accent hover:bg-accent/10 transition-all">
                    <Globe className="w-4 h-4" />
                  </a>
                  <a href="#" className="w-10 h-10 rounded-full bg-foreground/5 border border-border flex items-center justify-center text-gray-400 hover:text-foreground hover:border-accent hover:bg-accent/10 transition-all">
                    <Mail className="w-4 h-4" />
                  </a>
                  <a href="#" className="w-10 h-10 rounded-full bg-foreground/5 border border-border flex items-center justify-center text-gray-400 hover:text-foreground hover:border-accent hover:bg-accent/10 transition-all">
                    <Share2 className="w-4 h-4" />
                  </a>
                </div>
              </div>
              
              <div>
                <h4 className="text-foreground font-bold mb-6 text-sm uppercase tracking-wider">Platform</h4>
                <ul className="space-y-3 text-sm text-gray-400">
                  <li><Link href="/data" className="hover:text-accent transition-colors">Data Architecture Hub</Link></li>
                  <li><Link href="/forecasting" className="hover:text-accent transition-colors">Forecasting Analytics</Link></li>
                  <li><Link href="/planning" className="hover:text-accent transition-colors">Prescriptive War-Room</Link></li>
                  <li><Link href="/chatbot" className="hover:text-accent transition-colors">AI Generative Chatbot</Link></li>
                </ul>
              </div>

              <div>
                <h4 className="text-foreground font-bold mb-6 text-sm uppercase tracking-wider">Company & Legal</h4>
                <ul className="space-y-3 text-sm text-gray-400">
                  <li><a href="#" className="hover:text-foreground transition-colors">Security & Compliance</a></li>
                  <li><a href="#" className="hover:text-foreground transition-colors">Privacy Policy</a></li>
                  <li><a href="#" className="hover:text-foreground transition-colors">Terms of Service</a></li>
                  <li><a href="#" className="hover:text-foreground transition-colors">Contact Enterprise Sales</a></li>
                </ul>
              </div>
            </div>
            
            <div className="pt-8 border-t border-border flex flex-col md:flex-row items-center justify-between gap-4 text-xs font-mono text-gray-500">
              <p>© 2026 ForecastIQ Technologies. </p>
              <div className="flex gap-6 text-accent/70">
                <span>[ STATUS: ONLINE ]</span>
                <span>[ VERSION: 1.0.0 ]</span>
              </div>
            </div>
          </div>
        </motion.footer>

      </main>
    </div>
  );
}
