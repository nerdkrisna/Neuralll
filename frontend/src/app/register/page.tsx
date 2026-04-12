"use client";

import Link from "next/link";
import { ArrowRight, Zap, Target } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

export default function RegisterPage() {
  const router = useRouter();
  const [isLoading, setIsLoading] = useState(false);

  const handleRegister = (e: React.FormEvent) => {
    e.preventDefault();
    setIsLoading(true);
    
    // Simulate API call
    setTimeout(() => {
      router.push("/login"); // Redirect to login after registration
    }, 1000);
  };

  return (
    <div className="min-h-screen flex items-center justify-center relative overflow-hidden bg-background">
      {/* Background decorations */}
      <div className="absolute inset-0 z-0">
        <div className="absolute top-1/4 right-1/4 w-[600px] h-[600px] bg-accent opacity-10 rounded-full blur-[150px]" />
        <div className="absolute bottom-1/4 left-1/4 w-[400px] h-[400px] bg-accent opacity-10 rounded-full blur-[120px]" />
      </div>

      <div className="z-10 w-full max-w-lg p-8 rounded-2xl bg-card border border-border shadow-2xl backdrop-blur-xl my-8">
        <div className="flex flex-col items-center mb-8">
          <div className="w-12 h-12 rounded-xl bg-accent/20 border border-accent/50 flex items-center justify-center mb-4">
            <Target className="w-6 h-6 text-accent-light" />
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-foreground text-center">Start Forecasting</h1>
          <p className="text-sm text-gray-400 mt-2 text-center max-w-xs">
            Create an account to gain access to enterprise-grade AI prediction models.
          </p>
        </div>

        <form className="space-y-4" onSubmit={handleRegister}>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1" htmlFor="firstName">
                First Name
              </label>
              <input
                type="text"
                id="firstName"
                className="w-full px-4 py-2 bg-black/50 border border-border rounded-lg text-foreground focus:outline-none focus:ring-2 focus:ring-accent/50 transition-all placeholder:text-gray-600"
                placeholder="Jane"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1" htmlFor="lastName">
                Last Name
              </label>
              <input
                type="text"
                id="lastName"
                className="w-full px-4 py-2 bg-black/50 border border-border rounded-lg text-foreground focus:outline-none focus:ring-2 focus:ring-accent/50 transition-all placeholder:text-gray-600"
                placeholder="Doe"
              />
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-300 mb-1" htmlFor="email">
              Work Email
            </label>
            <input
              type="email"
              id="email"
              className="w-full px-4 py-2 bg-black/50 border border-border rounded-lg text-foreground focus:outline-none focus:ring-2 focus:ring-accent/50 transition-all placeholder:text-gray-600"
              placeholder="name@company.com"
            />
          </div>
          
          <div>
            <label className="block text-sm font-medium text-gray-300 mb-1" htmlFor="company">
              Company Name
            </label>
            <input
              type="text"
              id="company"
              className="w-full px-4 py-2 bg-black/50 border border-border rounded-lg text-foreground focus:outline-none focus:ring-2 focus:ring-accent/50 transition-all placeholder:text-gray-600"
              placeholder="Acme Corp"
            />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-300 mb-1" htmlFor="password">
              Password
            </label>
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
            className="w-full flex items-center justify-center py-3 px-4 bg-white hover:bg-gray-100 text-black rounded-lg font-semibold transition-colors mt-6 gap-2 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {isLoading ? "Creating Account..." : "Create Account"} <ArrowRight className="w-4 h-4" />
          </button>
        </form>

        <div className="mt-8 pt-6 border-t border-border/50 text-center text-sm text-gray-400">
          Already have an account?{" "}
          <Link href="/login" className="text-white hover:text-accent-light transition-colors font-medium">
            Log in instead
          </Link>
        </div>
      </div>
    </div>
  );
}
