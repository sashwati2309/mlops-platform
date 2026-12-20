import { Slot } from "radix-ui";
import { Tooltip } from "@/components/ui/tooltip";
import { useAuth } from "@/lib/auth";
import { deniedReason, type Capability } from "@/lib/permissions";

/**
 * Wraps an action control. If the current user lacks the capability the control stays focusable
 * but is marked aria-disabled, its activation is swallowed, and a tooltip explains why — viewers
 * can see what is possible without being able to do it.
 */
export function PermissionGate({
  capability,
  children,
  hide,
}: {
  capability: Capability;
  children: React.ReactElement;
  hide?: boolean;
}) {
  const { can, user } = useAuth();
  if (can(capability)) return children;
  if (hide) return null;
  const block = (e: React.SyntheticEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };
  return (
    <Tooltip content={deniedReason(user?.role, capability)}>
      <Slot.Root
        aria-disabled="true"
        data-permission-denied={capability}
        onClickCapture={block}
        className="cursor-not-allowed"
      >
        {children}
      </Slot.Root>
    </Tooltip>
  );
}
