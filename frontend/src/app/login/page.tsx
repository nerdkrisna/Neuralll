"use client";

import Link from "next/link";
import { ArrowRight, Zap } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

export default function LoginPage() {
  const router = useRouter();
  const [isLoading, setIsLoading] = useState(false);

  const handleLogin = (e: React.FormEvent) => {
    e.preventDefault();
    setIsLoading(true);
    
    // Simulate API call
    setTimeout(() => {
      router.push("/");
    }, 1000);
  };

  return (
    <div className="min-h-screen flex items-center justify-center relative overflow-hidden bg-background">
      {/* Background decorations */}
      <div className="absolute inset-0 z-0">
        <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-accent opacity-20 rounded-full blur-[100px]" />
        <div className="absolute bottom-1/4 right-1/4 w-[500px] h-[500px] bg-accent opacity-10 rounded-full blur-[120px]" />
      </div>

      <div className="z-10 w-full max-w-md p-8 rounded-2xl bg-card border border-border shadow-2xl backdrop-blur-xl">
        <div className="flex flex-col items-center mb-8">
          <div className="w-12 h-12 rounded-xl bg-accent/20 border border-accent/50 flex items-center justify-center mb-4">
            <Zap className="w-6 h-6 text-accent-light" />
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-foreground">Welcome Back</h1>
          <p className="text-sm text-gray-400 mt-2 text-center">
            Log in to access your ForecastIQ dashboard.
          </p>
        </div>

        <form className="space-y-4" onSubmit={handleLogin}>
          <div>
            <label className="block text-sm font-medium text-gray-300 mb-1" htmlFor="email">
              Email
            </label>
            <input
              type="email"
              id="email"
              className="w-full px-4 py-2 bg-black/50 border border-border rounded-lg text-foreground focus:outline-none focus:ring-2 focus:ring-accent/50 transition-all placeholder:text-gray-600"
              placeholder="name@company.com"
            />
          </div>
          
          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="block text-sm font-medium text-gray-300" htmlFor="password">
                Password
              </label>
              <Link href="#" className="text-xs text-accent-light hover:underline">
                Forgot password?
              </Link>
            </div>
            <input
              type="password"
              id="password"
              className="w-full px-4 py-2 bg-black/50 border border-border rounded-lg text-foreground focus:outline-none focus:ring-2 focus:ring-accent/50 transition-all placeholder:text-gray-600"
              placeholder="••••••••"
            />
          </div>

          <button
            type="submit"
            disabled={isLoading}
            className="w-full flex items-center justify-center py-2.5 px-4 bg-accent hover:bg-accent-light text-white rounded-lg font-medium transition-colors mt-6 gap-2 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {isLoading ? "Signing In..." : "Sign In"} <ArrowRight className="w-4 h-4" />
          </button>
        </form>

        <div className="mt-8 pt-6 border-t border-border/50 text-center text-sm text-gray-400">
          Don&apos;t have an account?{" "}
          <Link href="/register" className="text-accent-light hover:text-white transition-colors">
            Request Access
          </Link>
        </div>
      </div>
    </div>
  );
}
