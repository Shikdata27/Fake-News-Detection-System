import { BadgeCheck, CircleHelp, Info, Scale, SearchX, ShieldAlert } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { VerifyResponse } from "@/api/client";
import { Alert } from "@/components/ui/alert";
import type { Tone } from "@/components/ui/badge";
import { EvidenceCard } from "./EvidenceCard";
import { Signals } from "./Signals";

const VERDICT: Record<Exclude<VerifyResponse["verdict"], "none">, [Tone, typeof Info]> = {
  rated_false: ["danger", ShieldAlert],
  rated_true: ["success", BadgeCheck],
  ratings_conflict: ["warning", Scale],
};

function languageName(code: string, ui: string): string {
  if (code === "und") return "—";
  try { return new Intl.DisplayNames([ui], { type: "language" }).of(code) ?? code; }
  catch { return code; }
}

export function Results({ result }: { result: VerifyResponse }) {
  const { t, i18n } = useTranslation();
  const { verdict, reason, input } = result;
  // No verdict is never styled as good or bad news.
  const [tone, Icon] = verdict === "none"
    ? (["info", reason === "no_candidates" ? SearchX : CircleHelp] as const)
    : VERDICT[verdict];

  return (
    <section className="space-y-4">
      <Alert tone={tone} icon={<Icon size={20} />}
        title={verdict === "none" ? t(`reason.${reason}`) : t(`verdict.${verdict}`)}>
        {verdict === "none" ? t(`reasonBody.${reason}`) : t(`verdictBody.${verdict}`)}
      </Alert>
      <p className="text-sm text-muted-foreground">
        {t("result.language", { language: languageName(input.language, i18n.language) })}
      </p>
      {input.title && <p className="text-sm font-medium" dir="auto">{input.title}</p>}
      {input.truncated && <p className="text-sm text-warning">{t("result.truncated")}</p>}

      {result.evidence.length > 0 && (
        <>
          <h2 className="font-semibold">{t("result.evidence")}</h2>
          {result.evidence.map((e, i) => <EvidenceCard key={`${e.id}-${i}`} evidence={e} />)}
        </>
      )}
      <Signals signals={result.signals} />
      <ul className="space-y-1 text-sm text-muted-foreground">
        {result.warnings.map((w) => (
          <li key={w.code} className="flex gap-2">
            <Info aria-hidden size={16} className="mt-0.5 shrink-0" />
            {t(`warning.${w.code}`, { defaultValue: w.message })}
          </li>
        ))}
      </ul>
      <p className="text-xs text-muted-foreground">{t("result.requestId", { id: result.request_id })}</p>
    </section>
  );
}
