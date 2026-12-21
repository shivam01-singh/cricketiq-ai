export function LogoMark({ size = 32 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden>
      <circle cx="32" cy="32" r="26" fill="#070d10" stroke="#3dff8a" strokeWidth="3" />
      <path d="M12 26c8 3 14 3 20 0s12-3 20 0" fill="none" stroke="#fff" strokeOpacity=".35" strokeWidth="2" strokeDasharray="2 4" />
      <path d="M12 44c8-1 12-14 18-14s9 8 12 8 6-6 10-10" fill="none" stroke="#3dff8a" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="52" cy="28" r="3.2" fill="#c5ff3d" />
    </svg>
  )
}
export function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <LogoMark />
      <div className="display text-2xl leading-none">CRICKIT<span className="text-neon"> AI</span></div>
    </div>
  )
}
