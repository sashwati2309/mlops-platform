import { useQuery, useQueryClient } from "@tanstack/react-query";
import { createContext, useCallback, useContext, useEffect, useMemo, type ReactNode } from "react";
import { setUnauthorizedHandler, tokenStore } from "./api/client";
import { api } from "./api/endpoints";
import { qk } from "./api/hooks";
import type { LoginRequest, User } from "./api/types";
import { can, type Capability } from "./permissions";

interface AuthContextValue {
  user: User | null;
  isLoading: boolean;
  isAuthenticated: boolean;
  login: (credentials: LoginRequest) => Promise<User>;
  logout: () => void;
  can: (capability: Capability) => boolean;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const qc = useQueryClient();
  const hasToken = !!tokenStore.get();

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
    setUnauthorizedHandler(() => {
      const wasLoggedIn = !!tokenStore.get();
      logout();
      if (wasLoggedIn && !window.location.pathname.endsWith("/login")) {
        const next = encodeURIComponent(window.location.pathname + window.location.search);
        window.location.assign(
          `${import.meta.env.BASE_URL.replace(/\/$/, "")}/login?next=${next}&expired=1`,
        );
      }
    });
    return () => setUnauthorizedHandler(null);
  }, [logout]);

  const login = useCallback(
    async (credentials: LoginRequest) => {
      const res = await api.login(credentials);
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
      login,
      logout,
      can: (capability) => can(user?.role, capability),
    }),
    [user, hasToken, me.isPending, login, logout],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside <AuthProvider>");
  return ctx;
}
