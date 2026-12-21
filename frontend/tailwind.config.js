export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: { 950: '#04070a', 900: '#070d10', 800: '#0b1317', 700: '#111c21', 600: '#1a2a31' },
        neon: '#3dff8a', lime: '#c5ff3d', cyan: '#27d3f5', violet: '#8b6cff', alert: '#ff4d5e',
      },
      fontFamily: {
        display: ['"Barlow Condensed"', 'Impact', 'sans-serif'],
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
}
