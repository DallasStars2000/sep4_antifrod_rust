FROM scratch

WORKDIR /app

COPY sep4_antifrod_rust /app/sep4_antifrod_rust
COPY static /app/static

EXPOSE 8080

CMD ["/app/sep4_antifrod_rust"]