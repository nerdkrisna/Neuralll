/**
 * ForecastIQ Logo — Graph-inspired mark
 * A stylized upward trend line with prediction dots,
 * symbolizing forecasting intelligence.
 */
export default function ForecastIQLogo({ size = 32, className = "" }: { size?: number; className?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
    >
      {/* Rounded square background */}
      <rect width="40" height="40" rx="10" fill="url(#logoBg)" />

      {/* Grid lines - subtle */}
      <line x1="10" y1="10" x2="10" y2="32" stroke="rgba(212,255,0,0.15)" strokeWidth="0.5" />
      <line x1="18" y1="10" x2="18" y2="32" stroke="rgba(212,255,0,0.15)" strokeWidth="0.5" />
      <line x1="26" y1="10" x2="26" y2="32" stroke="rgba(212,255,0,0.15)" strokeWidth="0.5" />
      <line x1="34" y1="10" x2="34" y2="32" stroke="rgba(212,255,0,0.15)" strokeWidth="0.5" />
      <line x1="6" y1="14" x2="36" y2="14" stroke="rgba(212,255,0,0.1)" strokeWidth="0.5" />
      <line x1="6" y1="20" x2="36" y2="20" stroke="rgba(212,255,0,0.1)" strokeWidth="0.5" />
      <line x1="6" y1="26" x2="36" y2="26" stroke="rgba(212,255,0,0.1)" strokeWidth="0.5" />

      {/* Main trend line — bold upward curve */}
      <path
        d="M7 30 Q14 28 17 22 T27 14 L34 10"
        stroke="url(#lineGrad)"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        fill="none"
      />

      {/* Shaded area under the curve */}
      <path
        d="M7 30 Q14 28 17 22 T27 14 L34 10 V32 H7 Z"
        fill="url(#areaGrad)"
      />

      {/* Prediction zone — dashed extension */}
      <path
        d="M27 14 L34 10"
        stroke="#d4ff00"
        strokeWidth="1.5"
        strokeDasharray="2 2"
        strokeLinecap="round"
        opacity="0.6"
      />

      {/* Data points */}
      <circle cx="7" cy="30" r="2" fill="#d4ff00" opacity="0.9" />
      <circle cx="17" cy="22" r="2" fill="#d4ff00" opacity="0.9" />
      <circle cx="27" cy="14" r="2.5" fill="#d4ff00">
        {/* Glow pulse on the "current" data point */}
      </circle>

      {/* Prediction dot — hollow */}
      <circle cx="34" cy="10" r="2.5" fill="none" stroke="#d4ff00" strokeWidth="1.5" opacity="0.7" />

      {/* Gradient definitions */}
      <defs>
        <linearGradient id="logoBg" x1="0" y1="0" x2="40" y2="40">
          <stop offset="0%" stopColor="#0d0d0d" />
          <stop offset="100%" stopColor="#111111" />
        </linearGradient>
        <linearGradient id="lineGrad" x1="7" y1="30" x2="34" y2="10">
          <stop offset="0%" stopColor="#ffffff" stopOpacity="0.4" />
          <stop offset="50%" stopColor="#d4ff00" />
          <stop offset="100%" stopColor="#d4ff00" stopOpacity="0.8" />
        </linearGradient>
        <linearGradient id="areaGrad" x1="20" y1="10" x2="20" y2="32">
          <stop offset="0%" stopColor="#d4ff00" stopOpacity="0.15" />
          <stop offset="100%" stopColor="#d4ff00" stopOpacity="0.02" />
        </linearGradient>
      </defs>
    </svg>
  );
}
