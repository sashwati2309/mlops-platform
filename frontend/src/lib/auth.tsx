import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { setUnauthorizedHandler, tokenStore } from "./api/client";
import { api } from "./api/endpoints";
import { qk } from "./api/hooks";
import type { LoginRequest, User } from "./api/types";
import { can, type Capability } from "./permissions";

interface AuthContextValue {
  user: User | null;
  isLoading: boolean;
  isAuthenticated: boolean;
  /** True after the API rejected a token that used to work (expired or revoked). */
  sessionExpired: boolean;
  /**
   * Why the session ended: `revoked` when the password was changed (the API's `token_revoked`),
   * `expired` for any other 401 on a token that used to work, null while signed in.
   */
  sessionEndReason: SessionEndReason | null;
  login: (credentials: LoginRequest) => Promise<User>;
  /**
   * Changes the signed-in user's password (`POST /auth/password`) and switches to the fresh token
   * the API returns — every token issued before the change is revoked server-side.
   */
  changePassword: (currentPassword: string, newPassword: string) => Promise<User>;
  logout: () => void;
  can: (capability: Capability) => boolean;
}

export type SessionEndReason = "expired" | "revoked";

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const qc = useQueryClient();
  const hasToken = !!tokenStore.get();
  const [sessionEndReason, setSessionEndReason] = useState<SessionEndReason | null>(null);

  const me = useQuery({
    queryKey: qk.me,
    queryFn: api.me,
    enabled: hasToken,
    staleTime: 5 * 60_000,
    retry: false,
  });

  const logout = useCallback(() => {
    tokenStore.clear();
    qc.setQueryData(qk.me, null);
    qc.removeQueries({ predicate: (q) => q.queryKey[0] !== "system" });
  }, [qc]);

  useEffect(() => {
    // A 401 from any request means the token is no longer valid. Dropping the
    // session re-renders <RequireAuth>, which routes to /login?next=…&expired=1
    // inside the SPA (no full reload, no lost client state such as theme).
    setUnauthorizedHandler((error) => {
      if (!tokenStore.get()) return;
      setSessionEndReason(error.code === "token_revoked" ? "revoked" : "expired");
      logout();
    });
    return () => setUnauthorizedHandler(null);
  }, [logout]);

  const login = useCallback(
    async (credentials: LoginRequest) => {
      const res = await api.login(credentials);
      tokenStore.set(res.access_token);
      setSessionEndReason(null);
      qc.setQueryData(qk.me, res.user);
      return res.user;
    },
    [qc],
  );

  const changePassword = useCallback(
    async (currentPassword: string, newPassword: string) => {
      const res = await api.changePassword({
        current_password: currentPassword,
        new_password: newPassword,
      });
      tokenStore.set(res.access_token);
      qc.setQueryData(qk.me, res.user);
      return res.user;
    },
    [qc],
  );

  const user = hasToken ? (me.data ?? null) : null;
  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      isLoading: hasToken && me.isPending,
      isAuthenticated: !!user,
      sessionExpired: sessionEndReason !== null,
      sessionEndReason,
      login,
      changePassword,
      logout,
      can: (capability) => can(user?.role, capability),
    }),
    [user, hasToken, me.isPending, sessionEndReason, login, changePassword, logout],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside <AuthProvider>");
  return ctx;
}
