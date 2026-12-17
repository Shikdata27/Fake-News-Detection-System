import { useTranslation } from "react-i18next";
import { Card } from "@/components/ui/card";

export function AboutPage() {
  const { t } = useTranslation();
  return (
    <Card>
      <h2 className="font-semibold">{t("about.title")}</h2>
      <ul className="mt-3 list-disc space-y-2 pl-5 text-sm">
        {(["match", "noMatch", "style", "source"] as const).map((k) => <li key={k}>{t(`about.${k}`)}</li>)}
      </ul>
    </Card>
  );
}
