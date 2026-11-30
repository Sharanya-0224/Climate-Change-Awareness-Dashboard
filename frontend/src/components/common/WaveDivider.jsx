import React from 'react';

/**
 * Flat vector contour wave bands inspired by organic topographic layers.
 * Strictly solid fills from :root CSS variables, optional thin cream seam lines.
 * Zero gradients, zero blur.
 */
const PRESETS = {
  'teal-to-cream': {
    bg: 'var(--deep-teal)',
    layers: ['var(--river)', 'var(--pine-sage)', 'var(--sage)', 'var(--cream)'],
    stroke: 'var(--cream)',
  },
  'cream-to-sand': {
    bg: 'var(--cream)',
    layers: ['var(--stone)', 'var(--sand)'],
    stroke: 'none',
  },
  'sand-to-terracotta': {
    bg: 'var(--sand)',
    layers: ['var(--clay)', 'var(--terracotta)'],
    stroke: 'var(--cream)',
  },
  'terracotta-to-sage': {
    bg: 'var(--terracotta)',
    layers: ['var(--rust)', 'var(--clay)', 'var(--sage-light)'],
    stroke: 'var(--cream)',
  },
  'sage-to-soil': {
    bg: 'var(--sage-light)',
    layers: ['var(--moss)', 'var(--earth)', 'var(--soil)'],
    stroke: 'var(--cream)',
  },
  'forest-to-cream': {
    bg: 'var(--forest)',
    layers: ['var(--moss)', 'var(--sage)', 'var(--cream)'],
    stroke: 'var(--cream)',
  },
  'cream-to-soil': {
    bg: 'var(--cream)',
    layers: ['var(--stone)', 'var(--earth)', 'var(--soil)'],
    stroke: 'none',
  },
  'river-to-cream': {
    bg: 'var(--river)',
    layers: ['var(--river-soft)', 'var(--sage)', 'var(--cream)'],
    stroke: 'var(--cream)',
  },
};

const WAVE_PATHS = [
  'M0,26 C220,76 420,4 680,44 C940,84 1180,14 1440,52 L1440,160 L0,160 Z',
  'M0,58 C260,12 520,96 810,56 C1060,22 1260,82 1440,48 L1440,160 L0,160 Z',
  'M0,92 C310,128 580,54 880,96 C1130,130 1300,76 1440,94 L1440,160 L0,160 Z',
  'M0,124 C290,94 610,148 960,118 C1190,98 1340,132 1440,120 L1440,160 L0,160 Z',
];

export default function WaveDivider({
  preset = 'teal-to-cream',
  flip = false,
  className = '',
  heightClass = 'h-20 sm:h-28',
}) {
  const cfg = PRESETS[preset] || PRESETS['teal-to-cream'];
  const count = cfg.layers.length;
  const startIndex = WAVE_PATHS.length - count;

  return (
    <div
      aria-hidden="true"
      className={`w-full overflow-hidden leading-none select-none ${heightClass} ${className}`}
      style={{ backgroundColor: cfg.bg }}
    >
      <svg
        viewBox="0 0 1440 160"
        preserveAspectRatio="none"
        className={`w-full h-full block ${flip ? 'scale-x-[-1]' : ''}`}
      >
        {cfg.layers.map((fill, idx) => (
          <path
            key={idx}
            d={WAVE_PATHS[startIndex + idx]}
            fill={fill}
            stroke={cfg.stroke !== 'none' ? cfg.stroke : undefined}
            strokeWidth={cfg.stroke !== 'none' ? '1.4' : undefined}
            strokeOpacity={cfg.stroke !== 'none' ? '0.65' : undefined}
          />
        ))}
      </svg>
    </div>
  );
}
