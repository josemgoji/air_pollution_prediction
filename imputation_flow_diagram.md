# Flujo de Imputación - ImputationService

```mermaid
graph TD
    A[Inicio: impute()] --> B{¿Filtrado por fechas?}
    B -->|Sí| C[Aplicar filtro start_date/end_date]
    B -->|No| D[Usar DataFrame completo]
    C --> E[Verificar DatetimeIndex]
    D --> E
    E --> F[Paso 1: Imputar gaps pequeños]

    F --> G[impute_small_gaps()]
    G --> H[Identificar gaps <= small_gap_threshold]
    H --> I[Interpolación lineal]
    I --> J[Paso 2: Seleccionar mejor fragmento]

    J --> K[_select_best_fragment()]
    K --> L[_split_fragments_by_large_gaps()]
    L --> M[Identificar gaps > select_gap_threshold]
    M --> N[Crear fragmentos separados]

    N --> O{¿Criterio de selección?}
    O -->|length| P[Maximizar longitud]
    O -->|density| Q[Maximizar densidad]
    O -->|completeness| R[Maximizar completitud]
    O -->|arima_quality| S[Maximizar calidad ARIMA]
    O -->|composite| T[Score compuesto ponderado]

    P --> U[Calcular métricas individuales]
    Q --> U
    R --> U
    S --> U
    T --> V[_calculate_composite_score()]
    V --> W[Normalizar métricas min-max]
    W --> X[Aplicar pesos configurables]
    X --> U

    U --> Y[Seleccionar mejor fragmento]
    Y --> Z[Paso 3: Ajustar ARIMA]

    Z --> AA[_fit_arima_from_best_fragment()]
    AA --> BB[Imputar gaps pequeños en fragmento]
    BB --> CC[auto_arima() con parámetros]
    CC --> DD[Obtener orden (p,d,q) y coeficientes]

    DD --> EE[Paso 4: Imputar gaps restantes]
    EE --> FF[_impute_with_fixed_arima()]

    FF --> GG[Identificar gaps restantes]
    GG --> HH{¿Tamaño del gap?}
    HH -->|<= small_gap_threshold| II[Interpolación local fallback]
    HH -->|> small_gap_threshold| JJ[Simulación ARIMA]

    JJ --> KK{¿Gap > chunk_size?}
    KK -->|No| LL[Simulación directa]
    KK -->|Sí| MM[Simulación por trozos]

    LL --> NN[_simula_arima_serie_param()]
    MM --> OO[Simular chunk_size observaciones]
    OO --> PP[Actualizar serie extendida]
    PP --> QQ[Repetir hasta completar gap]
    QQ --> NN

    NN --> RR[Des-diferenciar si d > 0]
    RR --> SS[Aplicar recorte >= 0]
    SS --> TT[Actualizar DataFrame]

    II --> TT
    TT --> UU[Crear logs de imputación]
    UU --> VV[Crear resumen de fragmentos]
    VV --> WW[Retornar ImputationResult]

    WW --> XX[Fin]

    %% Estilos
    classDef startEnd fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef process fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef decision fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef arima fill:#e8f5e8,stroke:#2e7d32,stroke-width:2px
    classDef criteria fill:#fce4ec,stroke:#c2185b,stroke-width:2px

    class A,XX startEnd
    class F,G,H,I,J,K,L,M,N,U,Y,Z,AA,BB,CC,DD,EE,FF,GG,LL,MM,NN,OO,PP,QQ,RR,SS,TT,UU,VV,WW process
    class B,O,HH,KK decision
    class CC,DD,NN,RR arima
    class O,P,Q,R,S,T,V,W,X criteria
```

## Detalles de los Componentes

### 1. **Criterios de Selección de Fragmentos**

- **length**: Duración del fragmento (peso: 0.3)
- **density**: Densidad de observaciones (peso: 0.3)
- **completeness**: Completitud temporal (peso: 0.25)
- **arima_quality**: Calidad para ARIMA (peso: 0.25)
- **composite**: Combinación ponderada de todos los criterios

### 2. **Proceso de Imputación**

1. **Gaps pequeños** (≤ small_gap_threshold): Interpolación lineal
2. **Selección de fragmento**: Mejor según criterio configurado
3. **Ajuste ARIMA**: auto_arima en el fragmento seleccionado
4. **Imputación restante**: Simulación ARIMA con parámetros fijos

### 3. **Manejo de Gaps Grandes**

- **Gaps ≤ chunk_size**: Simulación directa
- **Gaps > chunk_size**: Simulación por trozos, actualizando la serie

### 4. **Logging y Resultados**

- Logs detallados de cada imputación
- Información completa de todos los fragmentos
- Métricas normalizadas y scores compuestos
- Parámetros ARIMA ajustados
