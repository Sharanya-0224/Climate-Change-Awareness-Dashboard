import React from 'react';

/**
 * Minimal single-weight line doodles layered over flat organic colour blobs.
 * All fills and strokes reference :root CSS variables.
 */

export function BotanicalSprigDoodle({
  className = 'w-32 h-36',
  stroke = 'var(--forest)',
  blobPrimary = 'var(--sage)',
  blobSecondary = 'var(--sand)',
}) {
  return (
    <svg
      viewBox="0 0 180 200"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <path
        d="M52,32 C84,18 128,44 126,92 C124,138 78,162 46,144 C18,128 18,46 52,32 Z"
        fill={blobPrimary}
      />
      <circle cx="136" cy="136" r="24" fill={blobSecondary} />
      <circle cx="140" cy="42" r="9" fill="var(--pine-sage)" />
      {/* Main stem */}
      <path
        d="M104,182 C96,136 90,88 106,24"
        stroke={stroke}
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      {/* Leaves */}
      <path
        d="M97,144 C70,136 52,118 48,100 C68,104 86,120 97,144 Z"
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M94,114 C68,100 54,80 56,62 C76,70 90,90 94,114 Z"
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M98,84 C118,74 134,58 140,44 C122,48 106,62 98,84 Z"
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M96,124 C118,116 138,102 146,84 C124,88 108,104 96,124 Z"
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M102,52 C86,44 76,30 78,16 C92,24 100,36 102,52 Z"
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function MountainRiverDoodle({
  className = 'w-64 h-44',
  stroke = 'var(--cream)',
  sunFill = 'var(--terracotta)',
  hillFill = 'var(--moss)',
  riverFill = 'var(--sage)',
}) {
  return (
    <svg
      viewBox="0 0 320 210"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      {/* Flat sun disc */}
      <circle cx="218" cy="56" r="24" fill={sunFill} />
      {/* Soft organic ground hills */}
      <path
        d="M18,168 C74,140 132,144 184,162 C230,178 272,152 304,164 L304,186 L18,186 Z"
        fill={hillFill}
      />
      {/* Winding river band */}
      <path
        d="M168,136 C192,146 132,158 156,174 C174,186 144,196 124,200 L176,200 C196,192 212,178 190,166 C168,154 206,144 184,136 Z"
        fill={riverFill}
      />
      {/* Mountain ridge line drawing */}
      <path
        d="M28,156 L92,72 L138,132 L182,58 L244,138 L272,102 L302,156"
        stroke={stroke}
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {/* Snowline squiggles */}
      <path
        d="M72,98 C82,106 90,94 100,102 C108,108 112,98 116,104"
        stroke={stroke}
        strokeWidth="1.3"
        strokeLinecap="round"
      />
      <path
        d="M162,90 C172,98 182,86 192,94 C200,100 206,92 212,96"
        stroke={stroke}
        strokeWidth="1.3"
        strokeLinecap="round"
      />
      {/* Minimal pine silhouettes */}
      <path
        d="M52,168 L52,134 M44,154 L52,142 L60,154 M46,144 L52,134 L58,144"
        stroke={stroke}
        strokeWidth="1.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M268,166 L268,136 M261,154 L268,144 L275,154 M262,145 L268,136 L274,145"
        stroke={stroke}
        strokeWidth="1.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {/* Cloud outline */}
      <path
        d="M66,54 C66,47 73,43 79,45 C82,38 94,38 97,46 C103,46 107,50 107,55 C107,60 102,63 96,63 L72,63 C68,63 66,59 66,54 Z"
        stroke={stroke}
        strokeWidth="1.4"
      />
    </svg>
  );
}

export function StoneStackDoodle({
  className = 'w-28 h-24',
  stroke = 'var(--soil)',
  fill = 'var(--sand)',
}) {
  return (
    <svg viewBox="0 0 140 110" fill="none" className={className} aria-hidden="true">
      <ellipse cx="64" cy="84" rx="44" ry="15" fill={fill} stroke={stroke} strokeWidth="1.5" />
      <ellipse cx="68" cy="58" rx="30" ry="12" fill="var(--stone)" stroke={stroke} strokeWidth="1.5" />
      <ellipse cx="66" cy="36" rx="18" ry="9" fill="var(--clay)" stroke={stroke} strokeWidth="1.5" />
      {/* Dotted cluster */}
      <circle cx="114" cy="38" r="1.6" fill={stroke} />
      <circle cx="122" cy="44" r="1.6" fill={stroke} />
      <circle cx="116" cy="50" r="1.6" fill={stroke} />
      <circle cx="124" cy="56" r="1.6" fill={stroke} />
    </svg>
  );
}

export function RiverWaveIcon({ className = 'w-14 h-8', stroke = 'var(--cream)' }) {
  return (
    <svg viewBox="0 0 96 42" fill="none" className={className} aria-hidden="true">
      <path
        d="M6,12 C20,4 32,20 48,12 C64,4 76,20 90,12"
        stroke={stroke}
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <path
        d="M6,23 C20,15 32,31 48,23 C64,15 76,31 90,23"
        stroke={stroke}
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <path
        d="M14,34 C28,26 40,40 56,33 C70,27 78,36 86,33"
        stroke={stroke}
        strokeWidth="1.4"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function MonsteraBlobDoodle({
  className = 'w-28 h-28',
  stroke = 'var(--forest)',
  blobPrimary = 'var(--sage)',
  blobSecondary = 'var(--pine-sage)',
}) {
  return (
    <svg viewBox="0 0 150 150" fill="none" className={className} aria-hidden="true">
      <path
        d="M36,28 C64,14 110,30 112,72 C114,110 74,132 42,118 C14,104 12,42 36,28 Z"
        fill={blobPrimary}
      />
      <ellipse cx="106" cy="94" rx="22" ry="30" fill={blobSecondary} />
      {/* Monstera leaf outline */}
      <path
        d="M52,134 C56,112 64,96 74,76"
        stroke={stroke}
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <path
        d="M74,26 C98,28 118,48 114,74 C112,86 102,94 90,98 L94,82 L80,86 C76,96 66,102 54,98 C34,90 26,64 38,44 C46,32 60,26 74,26 Z"
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      {/* Leaf slits */}
      <path
        d="M74,34 C72,56 70,74 66,94 M72,52 L96,44 M71,66 L102,64 M70,56 L46,50 M68,72 L44,74"
        stroke={stroke}
        strokeWidth="1.3"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function SunHillsDoodle({
  className = 'w-32 h-24',
  stroke = 'var(--soil)',
  sunFill = 'var(--clay)',
  hillPrimary = 'var(--sand)',
  hillSecondary = 'var(--terracotta)',
}) {
  return (
    <svg viewBox="0 0 180 120" fill="none" className={className} aria-hidden="true">
      <circle cx="126" cy="40" r="20" fill={sunFill} />
      <path
        d="M12,96 C44,64 78,68 112,96 Z"
        fill={hillPrimary}
      />
      <path
        d="M72,96 C104,58 138,62 170,96 Z"
        fill={hillSecondary}
      />
      {/* Line-drawn ridge contours */}
      <path
        d="M10,96 C44,62 78,66 114,96 M70,96 C104,56 140,60 172,96"
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinecap="round"
      />
      {/* Minimal rays & cloud */}
      <path
        d="M126,10 L126,16 M152,40 L158,40 M144,22 L149,17 M108,22 L103,17"
        stroke={stroke}
        strokeWidth="1.3"
        strokeLinecap="round"
      />
      <path
        d="M28,44 C28,38 34,34 40,36 C43,30 53,30 56,37 C61,37 64,40 64,44 C64,48 60,51 55,51 L33,51 C30,51 28,48 28,44 Z"
        stroke={stroke}
        strokeWidth="1.4"
      />
    </svg>
  );
}
