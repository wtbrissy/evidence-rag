# Synthetic security design note
A local-first service should minimize permissions and avoid exposing confidential material on public interfaces. Authentication, authorization, network isolation and audit logging are separate control layers. Prompt injection in retrieved source material should be treated as untrusted input.
