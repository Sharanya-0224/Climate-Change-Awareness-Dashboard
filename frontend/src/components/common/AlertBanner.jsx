import React from 'react';

/**
 * Standardized caveat & status banner used across all four model tabs.
 * Variants:
 *  - info    : calm blue-river tone (e.g. clipped_at_zero)
 *  - warning : sharp amber --alert-warning (e.g. has_skill === false)
 *  - caution : earthy rust/terracotta accent (e.g. beyond_test_period / beyond_training_range)
 *  - error   : sharp --alert-error (e.g. 422 / 503 / API offline)
 *  - success : --moss / --pine-sage (never neon green)
 */
const VARIANT_STYLES = {
  info: {
    container: 'bg-chart-ice text-deep-teal border-l-4 border-chart-deep',
    iconColor: 'var(--chart-deep)',
    label: 'Note',
  },
  warning: {
    container: 'bg-cream text-soil border-l-4 border-alert-warning',
    iconColor: 'var(--alert-warning)',
    label: 'Low Skill Warning',
  },
  caution: {
    container: 'bg-sand text-soil border-l-4 border-rust',
    iconColor: 'var(--rust)',
    label: 'Caution',
  },
  error: {
    container: 'bg-cream text-soil border-l-4 border-alert-error',
    iconColor: 'var(--alert-error)',
    label: 'Error',
  },
  success: {
    container: 'bg-cream text-forest border-l-4 border-moss',
    iconColor: 'var(--moss)',
    label: 'Status',
  },
};

function AlertIcon({ variant, color }) {
  if (variant === 'success') {
    return (
      <svg viewBox="0 0 20 20" fill="none" className="w-5 h-5 shrink-0 mt-0.5" aria-hidden="true">
        <circle cx="10" cy="10" r="8" stroke={color} strokeWidth="1.6" />
        <path
          d="M6.5,10.2 L9,12.7 L13.8,7.6"
          stroke={color}
          strokeWidth="1.7"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    );
  }
  if (variant === 'info') {
    return (
      <svg viewBox="0 0 20 20" fill="none" className="w-5 h-5 shrink-0 mt-0.5" aria-hidden="true">
        <circle cx="10" cy="10" r="8" stroke={color} strokeWidth="1.6" />
        <path d="M10,9 L10,14" stroke={color} strokeWidth="1.7" strokeLinecap="round" />
        <circle cx="10" cy="6.5" r="1" fill={color} />
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 20 20" fill="none" className="w-5 h-5 shrink-0 mt-0.5" aria-hidden="true">
      <path
        d="M10,2.8 L18,16.8 L2,16.8 Z"
        stroke={color}
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path d="M10,8 L10,12.2" stroke={color} strokeWidth="1.7" strokeLinecap="round" />
      <circle cx="10" cy="14.6" r="1" fill={color} />
    </svg>
  );
}

export default function AlertBanner({
  variant = 'info',
  title,
  children,
  className = '',
}) {
  const style = VARIANT_STYLES[variant] || VARIANT_STYLES.info;
  const role = variant === 'error' || variant === 'warning' ? 'alert' : 'status';

  return (
    <div
      role={role}
      className={`flex items-start gap-3 px-4 py-3 rounded-r-lg text-sm leading-relaxed ${style.container} ${className}`}
    >
      <AlertIcon variant={variant} color={style.iconColor} />
      <div className="min-w-0">
        {title && <p className="font-semibold tracking-tight">{title}</p>}
        <div className={title ? 'mt-0.5' : ''}>{children}</div>
      </div>
    </div>
  );
}
