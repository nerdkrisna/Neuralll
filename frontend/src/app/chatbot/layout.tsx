"use client";

import Navbar from "@/components/Navbar";

export default function ChatbotLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col h-screen w-full bg-background overflow-hidden text-foreground">
      <Navbar />
      
      {/* Container below Navbar */}
      <div className="flex flex-1 overflow-hidden pt-[76px]">
        {/* Main Content Area */}
        <div className="flex-1 flex flex-col min-w-0 relative h-full">
          {children}
        </div>
      </div>
    </div>
  );
}
