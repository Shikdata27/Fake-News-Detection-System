import { useTranslation } from "react-i18next";
import type { VerifyResponse } from "@/api/client";
import { Card } from "@/components/ui/card";

/** Context only: these never decide the verdict. */
export function Signals({ signals }: { signals: VerifyResponse["signals"] }) {
  const { t } = useTranslation();
  const { source, writing_style: style } = signals;
  if (!source && style.status !== "scored") return null;

  return (
    <div className="grid gap-4 sm:grid-cols-2">
      {source && (
        <Card>
          <h2 className="text-sm text-muted-foreground">{t("source.title")}</h2>
          <p className="font-semibold">{t(`source.label.${source.label}`)}</p>
          <p className="text-xs break-all text-muted-foreground">
            {[source.host, source.score === null ? null : `${source.score}/100`].filter(Boolean).join(" · ")}
          </p>
          <p className="mt-2 text-xs text-muted-foreground">{t("source.note")}</p>
        </Card>
      )}
      {style.status === "scored" && (
        <Card>
          <h2 className="text-sm text-muted-foreground">{t("style.title")}</h2>
          <p className="font-semibold">{t(`style.band.${style.band}`)}</p>
          <p className="text-xs text-muted-foreground">
            {t("style.score", { value: style.style_score.toFixed(2) })}
          </p>
          <details className="mt-2 text-xs">
            <summary className="cursor-pointer">{t("style.words")}</summary>
            {([["towardFake", style.toward_fake], ["towardCredible", style.toward_credible]] as const)
              .map(([key, terms]) => (
                <div key={key} className="mt-2">
                  <p className="font-medium">{t(`style.${key}`)}</p>
                  <p dir="auto">{terms.slice(0, 6).map((w) => w.term).join(", ") || "—"}</p>
                </div>
              ))}
          </details>
        </Card>
      )}
    </div>
  );
}
