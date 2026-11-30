import React from 'react';

const MOODS = {
  'deep-teal': 'bg-deep-teal text-cream',
  forest: 'bg-forest text-cream',
  river: 'bg-river text-cream',
  cream: 'bg-cream text-soil',
  sand: 'bg-sand text-soil',
  stone: 'bg-stone text-soil',
  terracotta: 'bg-terracotta text-cream',
  rust: 'bg-rust text-cream',
  'sage-light': 'bg-sage-light text-forest',
  soil: 'bg-soil text-cream',
};

export default function SectionBand({
  mood = 'cream',
  id,
  className = '',
  innerClassName = '',
  children,
}) {
  const moodClasses = MOODS[mood] || MOODS.cream;
  return (
    <section id={id} className={`w-full ${moodClasses} ${className}`}>
      <div className={`max-w-6xl mx-auto px-5 sm:px-8 py-14 sm:py-20 ${innerClassName}`}>
        {children}
      </div>
    </section>
  );
}
