import React from 'react';

/**
 * One labelled number input, sitting straight on the section background
 * (no card around it). Shows the allowed range and an error under the field.
 */
export default function NumberField({
  id,
  label,
  value,
  onChange,
  unit,
  hint,
  min,
  max,
  step = 'any',
  error,
  required = true,
}) {
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  return (
    <div>
      <label htmlFor={id} className="block text-sm font-semibold text-forest">
        {label}
        {!required && <span className="font-normal text-river-soft"> (optional)</span>}
      </label>
      <div className="mt-1.5 flex items-center gap-2">
        <input
          id={id}
          type="number"
          inputMode="decimal"
          value={value}
          min={min}
          max={max}
          step={step}
          required={required}
          onChange={(e) => onChange(e.target.value)}
          aria-invalid={Boolean(error)}
          aria-describedby={`${hint ? hintId : ''} ${error ? errorId : ''}`.trim() || undefined}
          className={`w-full max-w-[14rem] px-3 py-2 rounded-organic bg-cream text-soil border ${
            error ? 'border-alert-error' : 'border-earth/30'
          } focus:border-river`}
        />
        {unit && <span className="text-sm text-earth">{unit}</span>}
      </div>
      {hint && (
        <p id={hintId} className="mt-1 text-xs text-river-soft">
          {hint}
        </p>
      )}
      {error && (
        <p id={errorId} className="mt-1 text-xs font-medium text-alert-error">
          {error}
        </p>
      )}
    </div>
  );
}
