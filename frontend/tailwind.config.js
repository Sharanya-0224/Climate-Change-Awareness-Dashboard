/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        forest: 'var(--forest)',
        'deep-teal': 'var(--deep-teal)',
        river: 'var(--river)',
        'river-soft': 'var(--river-soft)',
        moss: 'var(--moss)',
        'pine-sage': 'var(--pine-sage)',
        sage: 'var(--sage)',
        'sage-light': 'var(--sage-light)',
        sand: 'var(--sand)',
        stone: 'var(--stone)',
        cream: 'var(--cream)',
        clay: 'var(--clay)',
        terracotta: 'var(--terracotta)',
        rust: 'var(--rust)',
        earth: 'var(--earth)',
        soil: 'var(--soil)',
        'chart-ice': 'var(--chart-ice)',
        'chart-mist': 'var(--chart-mist)',
        'chart-slate': 'var(--chart-slate)',
        'chart-deep': 'var(--chart-deep)',
        'alert-error': 'var(--alert-error)',
        'alert-warning': 'var(--alert-warning)',
      },
      fontFamily: {
        serif: ['"Cormorant Garamond"', 'Georgia', 'serif'],
        sans: ['"DM Sans"', 'system-ui', 'sans-serif'],
      },
      spacing: {
        18: '4.5rem',
        22: '5.5rem',
      },
      borderRadius: {
        organic: '1rem',
        pill: '9999px',
      },
    },
  },
  plugins: [],
};
