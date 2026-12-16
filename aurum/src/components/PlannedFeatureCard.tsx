interface PlannedFeatureCardProps {
  title: string;
  stepLabel: string;
  description: string;
  capabilities: string[];
  honestyNote?: string;
}

export function PlannedFeatureCard({
  title,
  stepLabel,
  description,
  capabilities,
  honestyNote,
}: PlannedFeatureCardProps) {
  return (
    <article className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-6 flex flex-col justify-between gap-4">
      <div className="space-y-3">
        <div className="flex items-start justify-between gap-3">
          <h3 className="text-sm font-semibold text-white leading-snug">
            {title}
          </h3>
          <span className="font-mono text-[11px] font-medium text-[#D4AF37] whitespace-nowrap shrink-0">
            {stepLabel}
          </span>
        </div>

        <p className="text-xs text-[#A0A7B4] leading-relaxed">{description}</p>

        <ul className="space-y-1.5 pt-1">
          {capabilities.map((cap) => (
            <li
              key={cap}
              className="text-xs text-white/80 flex items-start gap-2 leading-relaxed"
            >
              <span
                aria-hidden="true"
                className="text-[#D4AF37] font-mono select-none"
              >
                –
              </span>
              <span>{cap}</span>
            </li>
          ))}
        </ul>
      </div>

      {honestyNote ? (
        <div className="pt-3 border-t border-[#252E3F] text-[11px] text-[#A0A7B4] leading-relaxed">
          {honestyNote}
        </div>
      ) : null}
    </article>
  );
}
