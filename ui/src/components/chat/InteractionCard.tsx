import { ClipboardCheck, HelpCircle, Send, X } from "lucide-react";
import { useState } from "react";

import type { HarnessEvent, HumanInputSubmitRequest } from "@/api/client";
import { Markdown } from "@/components/common/Markdown";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";

export function InteractionCard({
  request,
  onSubmit,
}: {
  request: Extract<HarnessEvent, { event_type: "QuestionAsked" }>;
  onSubmit: (payload: HumanInputSubmitRequest) => void;
}) {
  const [answerText, setAnswerText] = useState("");
  const [showRejectBox, setShowRejectBox] = useState(false);
  const [rejectFeedback, setRejectFeedback] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const submitOnce = (payload: HumanInputSubmitRequest) => {
    if (submitting) return;
    setSubmitting(true);
    onSubmit(payload);
  };

  if (request.kind === "plan_approval") {
    return (
      <section
        aria-label="Plan approval required"
        className="rounded-xl border border-pinned/40 bg-pinned/5 p-4 shadow-panel"
      >
        <div className="flex flex-wrap items-center gap-2">
          <ClipboardCheck className="size-4 text-pinned" />
          <h2 className="text-sm font-medium">{request.question || "Review and approve plan"}</h2>
          <Tag tone="pinned">plan approval</Tag>
        </div>
        {request.plan && (
          <div className="mt-3 max-h-72 overflow-y-auto rounded-md border border-border bg-background px-3.5 py-2.5 text-xs">
            <Markdown>{request.plan}</Markdown>
          </div>
        )}
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <Button
            type="button"
            size="sm"
            className="h-8 text-xs"
            disabled={submitting}
            onClick={() =>
              submitOnce({
                plan_decision: "approve",
                selected_option: "Approve",
              })
            }
          >
            Approve
          </Button>
          <Button
            type="button"
            size="sm"
            variant="outline"
            className="h-8 text-xs"
            disabled={submitting}
            onClick={() =>
              submitOnce({
                plan_decision: "approve_auto_edits",
                selected_option: "Approve & auto-accept edits",
              })
            }
          >
            Approve &amp; auto-accept edits
          </Button>
          <Button
            type="button"
            size="sm"
            variant="outline"
            className="h-8 border-destructive/40 text-xs text-destructive hover:bg-destructive/10 hover:text-destructive"
            disabled={submitting}
            onClick={() => setShowRejectBox((v) => !v)}
          >
            Reject with feedback
          </Button>
        </div>
        {showRejectBox && (
          <form
            className="mt-3 flex flex-col gap-2 sm:flex-row"
            onSubmit={(e) => {
              e.preventDefault();
              submitOnce({
                plan_decision: "reject",
                answer: rejectFeedback.trim(),
                selected_option: "Reject with feedback",
              });
            }}
          >
            <input
              type="text"
              value={rejectFeedback}
              onChange={(e) => setRejectFeedback(e.target.value)}
              placeholder="What should Mel change in the plan?"
              aria-label="Plan rejection feedback"
              disabled={submitting}
              className="h-8 min-w-0 flex-1 rounded-md border border-border bg-background px-2.5 text-xs focus:ring-1 focus:ring-primary focus:outline-none"
            />
            <Button
              type="submit"
              size="sm"
              variant="destructive"
              className="h-8 gap-1 text-xs"
              disabled={submitting}
            >
              <X className="size-3.5" />
              Send feedback
            </Button>
          </form>
        )}
      </section>
    );
  }

  return (
    <section
      aria-label="Question from Mel"
      className="rounded-xl border border-primary/40 bg-primary/5 p-4 shadow-panel"
    >
      <div className="flex flex-wrap items-center gap-2">
        <HelpCircle className="size-4 text-primary" />
        <h2 className="text-sm font-medium">{request.question}</h2>
        <Tag tone="info">waiting for your answer</Tag>
      </div>
      {request.options && request.options.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-2" aria-label="Suggested answers">
          {request.options.map((opt, idx) => (
            <Button
              key={`${idx}-${opt}`}
              type="button"
              size="sm"
              variant="outline"
              className="h-8 text-xs"
              disabled={submitting}
              onClick={() =>
                submitOnce({
                  answer: opt,
                  selected_option: opt,
                })
              }
            >
              {idx + 1}. {opt}
            </Button>
          ))}
        </div>
      )}
      <form
        className="mt-3 flex items-center gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          const trimmed = answerText.trim();
          if (!trimmed) return;
          submitOnce({ answer: trimmed });
        }}
      >
        <input
          type="text"
          value={answerText}
          onChange={(e) => setAnswerText(e.target.value)}
          placeholder="Type your answer…"
          aria-label="Answer Mel's question"
          disabled={submitting}
          className="h-8 min-w-0 flex-1 rounded-md border border-border bg-background px-2.5 text-xs focus:ring-1 focus:ring-primary focus:outline-none"
        />
        <Button
          type="submit"
          size="sm"
          className="h-8 gap-1.5 text-xs"
          disabled={submitting || !answerText.trim()}
        >
          <Send className="size-3.5" />
          Answer
        </Button>
      </form>
    </section>
  );
}
