import { useMutation } from "@tanstack/react-query";
import { LoaderCircle } from "lucide-react";
import { useTranslation } from "react-i18next";
import { verify } from "@/api/client";
import { CheckForm } from "@/components/CheckForm";
import { ErrorAlert } from "@/components/ErrorAlert";
import { Results } from "@/components/Results";

export function CheckPage() {
  const { t } = useTranslation();
  const check = useMutation({ mutationFn: verify });
  return (
    <>
      <CheckForm busy={check.isPending} onSubmit={check.mutate} onReset={check.reset} />
      <div aria-live="polite" className="mt-6">
        {check.isPending && (
          <p className="flex items-center gap-2 text-sm text-muted-foreground">
            <LoaderCircle aria-hidden size={18} className="animate-spin" />{t("form.working")}
          </p>
        )}
        {check.isError && <ErrorAlert error={check.error} />}
        {check.data && <Results result={check.data} />}
      </div>
    </>
  );
}
