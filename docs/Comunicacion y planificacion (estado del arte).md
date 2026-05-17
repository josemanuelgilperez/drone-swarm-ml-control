# Estado del Arte: Comunicación y Planificación de Rutas en Enjambres de Drones
**Todo el contexto para entender cómo llegamos hasta NGASAC**

## PARTE I — ESTADO DEL ARTE

### 1. Comunicación en enjambres de UAVs

#### 1.1 El problema central: ¿cómo se coordinan los drones entre sí?
Cuando tienes varios drones trabajando juntos, la pregunta fundamental es: ¿qué sabe cada dron, y cómo lo comparte? La respuesta a esto ha evolucionado drásticamente en las últimas dos décadas.

**La suposición clásica (y su problema):** Los primeros trabajos sobre enjambres multi-UAV asumían que todos los agentes tenían acceso a la información global del sistema en todo momento: cada dron conocía la posición exacta de todos los demás, la situación del objetivo, y el estado completo del entorno. Esto es lo que se llama observabilidad completa (*full observability*).

Yang et al. (2025) lo reconocen explícitamente:
> "Most existing studies assume full observability—that both pursuers and evaders have complete access to each other's information—which significantly diverges from real-world applications." [Yang et al., 2025, p. 2]

Este supuesto hace los algoritmos mucho más fáciles de diseñar, pero completamente inútiles en la práctica. En el mundo real, un dron solo ve lo que tienen delante sus sensores.

#### 1.2 Evolución de los modelos de comunicación

* **Fase 1 — Comunicación centralizada (años 2000-2012):** Los primeros sistemas multi-UAV operaban con una estación terrestre central que recibía datos de todos los drones, calculaba las decisiones óptimas, y enviaba comandos de vuelta. Esto eliminaba el problema de coordinación, pero creaba un cuello de botella severo: si falla la comunicación con la base, el enjambre queda ciego. Además, la latencia de ida y vuelta hacía imposible las respuestas en tiempo real.
* **Fase 2 — Comunicación distribuida con topología fija (2012-2018):** Se empieza a modelar la comunicación entre drones como un grafo: cada nodo es un dron, y cada arista indica que dos drones pueden intercambiar información. Si dos drones están demasiado lejos el uno del otro, no existe arista entre ellos. Este es un avance fundamental porque reconoce que la comunicación tiene restricciones físicas. Un trabajo representativo de esta fase es Gu et al. (2018), citado en el paper como referencia [3]: "Multiple moving targets surveillance based on a cooperative network for multi-UAV" (IEEE Communications Magazine). Este trabajo diseña una red de cooperación entre UAVs para vigilancia multi-objetivo, asumiendo ya una topología de red variable.
* **Fase 3 — Comunicación bajo restricciones (2019-2022):** Aquí el campo da un salto cualitativo. Fei et al. (2022) [referencia 25 en NGASAC] proponen el primer modelo robusto de búsqueda cooperativa con red de comunicación limitada e incierta (*limited communication network*). Su trabajo demuestra que es posible diseñar estrategias cooperativas que funcionen correctamente incluso cuando los canales de comunicación son poco fiables, con pérdida de paquetes o ancho de banda reducido. Simultáneamente, Du et al. (2021) [referencia 36] estudian la persecución cooperativa en espacio aéreo urbano 2D bajo restricciones de comunicación, aportando perspectivas clave para el control cooperativo en entornos de bajo ancho de banda.
* **Fase 4 — Comunicación implícita vía atención en grafos (2023-presente):** El estado del arte actual no modela la comunicación como un canal de datos explícito, sino como un mecanismo de atención sobre el grafo de vecindad. En lugar de decir "el dron A envía su posición al dron B", el modelo aprende qué información de los vecinos es relevante y cuánto peso darle. Esto es exactamente lo que hace NGASAC con su *Multi-Head Graph Attention Network* (MHGAT).

#### 1.3 La posición de NGASAC en este mapa
NGASAC (Yang et al., 2025) adopta una posición peculiar en este eje: asume comunicación perfecta e instantánea entre todos los buscadores una vez que cualquiera detecta al objetivo:
> "Communication among searchers is always reliable. Once the evader is detected by any searcher, its position is instantaneously shared with all other searchers, with no communication delay or localization error considered." [Yang et al., 2025, p. 5]

Esto parece un retroceso respecto a Fei et al. (2022) o Du et al. (2021), pero tiene una justificación metodológica: los autores quieren aislar el problema de la planificación de búsqueda bajo observabilidad parcial de los problemas de comunicación. Tratan la comunicación como un supuesto simplificador y dejan explícitamente su relajación como trabajo futuro:
> "We plan to introduce more real-world constraints, such as communication limitations among multiple UAVs, localization errors, and individual agent failures." [Yang et al., 2025, p. 26]

---

### 2. Planificación de rutas en enjambres de drones

#### 2.1 El problema central: ¿cómo navegan sin chocarse y sin perderse?
La planificación de rutas (*path planning* o *trajectory planning*) en un enjambre de drones tiene que resolver simultáneamente varios subproblemas: evitar obstáculos, evitar colisiones entre drones del mismo enjambre, cubrir la mayor área posible, y llegar a los objetivos en el menor tiempo.

#### 2.2 Evolución de los enfoques

* **Fase 1 — Métodos clásicos deterministas (hasta ~2015):** Los enfoques originales para planificación de rutas multi-UAV venían de la robótica y la investigación de operaciones. Los más usados fueron:
    * **A* y sus variantes:** Algoritmos de búsqueda en grafos que encuentran el camino óptimo entre dos puntos. Perfectamente deterministas, pero no escalan bien con múltiples agentes y entornos dinámicos.
    * **Campos de potencial artificial:** Cada obstáculo genera una fuerza repulsiva y cada objetivo una fuerza atractiva. El dron simplemente "desciende" el campo de potencial. Rápido y fácil, pero con problemas de mínimos locales.
    * **RRT (Rapidly-exploring Random Trees):** Construye un árbol de exploración aleatoria del espacio. Lau et al. (2022) [referencia 13 en NGASAC] proponen una extensión temporal para múltiples AGVs en entornos desconocidos (*Multi-AGV's temporal memory-based RRT exploration*).
* **Fase 2 — Metaheurísticas bio-inspiradas (2010-2020):** Inspiradas en el comportamiento de colonias de hormigas, bandadas de pájaros o bancos de peces, estas técnicas aplican optimización evolutiva a la planificación de rutas cooperativa. Son buenos exploradores del espacio de soluciones pero computacionalmente costosos y difíciles de adaptar en tiempo real. Meng et al. (2024) [referencia 27 en NGASAC] representan el estado del arte de esta línea: proponen un "*Evolutionary state estimation-based multi-strategy jellyfish search algorithm*" (inspirado en medusas) para planificación de rutas cooperativa multi-UAV en entornos desconocidos, publicado en IEEE Transactions on Intelligent Vehicles. Duan et al. (2020) [referencia 4] aplican optimización inspirada en palomas (*pigeon-inspired optimization*) a la planificación de misiones de búsqueda y ataque multi-UAV. Yu y Lee (2023) [referencia 29] proponen un algoritmo de planificación de rutas multi-UAV eficiente para búsqueda de área colaborativa (*Efficient multi-UAV path planning for collaborative area search operations*), también basado en optimización clásica mejorada.
* **Fase 3 — Deep Reinforcement Learning para planificación (2019-presente):** El cambio de paradigma más importante. En lugar de optimizar una función de coste explícita, el agente aprende a planificar rutas interactuando con el entorno. Esto permite adaptarse a entornos desconocidos y dinámicos sin necesitar un modelo matemático del mundo. Xing et al. (2024) [referencia 14 en NGASAC] son un ejemplo directo: proponen un algoritmo DRL mejorado (MATD3) para planificación de trayectorias en formación cooperativa de múltiples UAVs en entornos con obstáculos desconocidos. Publicado en IEEE Transactions on Vehicular Technology. Liu et al. (2021) [referencia 5] trabajan en optimización de rutas cooperativas para vigilancia multi-UAV en entornos inciertos (*Cooperative path optimization for multiple UAVs surveillance in uncertain environment*, IEEE Internet of Things Journal).
* **Fase 4 — Estrategias de búsqueda por fases con DRL (2023-presente):** El estado del arte más reciente combina DRL con estrategias de búsqueda estructuradas por fases, que adaptan el comportamiento del enjambre según el estado del objetivo. NGASAC es un representante de esta fase.

---

## PARTE II — LECCIÓN PROGRESIVA: DE LOS FUNDAMENTOS A NGASAC

### Capa 1 — El problema de base: búsqueda y evasión (Pursuit-Evasion)
Todo el trabajo de NGASAC tiene raíces en un problema clásico de la teoría de control y la robótica llamado *pursuit-evasion* (persecución-evasión). La referencia fundacional es Chung, Hollinger e Isler (2011) [referencia 8 en NGASAC]: "Search and pursuit-evasion in mobile robotics: A survey." Autonomous Robots, 2011, 31, 299–316.

La idea es simple: tienes uno o más perseguidores (*searchers*) y un evasor (*evader*). Los perseguidores quieren encontrar y mantener en vista al evasor; el evasor quiere mantenerse oculto. Este modelo captura muchas situaciones reales: vigilancia de zonas restringidas, búsqueda y rescate, intercepción de drones no autorizados.

**¿Por qué es difícil?**
* El evasor se mueve y tiene comportamiento no predecible.
* Los perseguidores solo ven lo que tienen en su campo de visión (observabilidad parcial).
* Hay obstáculos que bloquean tanto la visión como el movimiento.
* Con múltiples perseguidores hay que coordinar quién va a dónde para no duplicar esfuerzos.

### Capa 2 — Modelado matemático: el POMDP
Para que una máquina pueda aprender a resolver este problema, necesitamos una formulación matemática. La que usa NGASAC se llama POMDP (*Partially Observable Markov Decision Process*).

Un POMDP se define como una tupla: $M = \{S, U, P, r, O, N, \gamma\}$
Donde:
* **S (estado):** la situación real del mundo (posición de todos los drones y del objetivo).
* **U (acción):** lo que puede hacer cada dron (acelerar, girar).
* **P (transición):** cómo cambia el mundo cuando un dron toma una acción.
* **r (recompensa):** señal de refuerzo que indica si la acción fue buena o mala.
* **O (observación):** lo que realmente ve cada dron (solo su entorno cercano, no el mundo entero).
* **N (número de agentes):** cuántos drones hay.
* **$\gamma$ (factor de descuento):** cuánto valoran los drones las recompensas futuras frente a las inmediatas.

La diferencia clave respecto a un MDP estándar (*Markov Decision Process*) es que en el POMDP, cada agente recibe una observación local $o_i$ que solo es una vista parcial del estado real $s$. Esto es lo que hace el problema tan difícil, y tan realista. En NGASAC, la observación local de cada buscador contiene tres tipos de información [Yang et al., 2025, p. 10]:
1.  **Información propia:** posición, velocidad, ángulo de cabeceo, percepción de obstáculos mediante radar.
2.  **Información de compañeros:** posición relativa, distancia, ángulo relativo de los demás buscadores.
3.  **Información del evasor:** solo disponible cuando el evasor está en el campo de visión de algún buscador.

### Capa 3 — El paradigma CTDE: la solución al dilema de coordinación
Aquí viene uno de los avances más importantes del MARL moderno, que NGASAC hereda directamente: el paradigma CTDE (*Centralized Training, Decentralized Execution*), al que el survey de Luo et al. (2025) [referencia 19 en NGASAC] dedica un análisis extenso.

**El dilema:**
* Para coordinar bien, los drones necesitan saber qué están haciendo los demás (centralización).
* Pero en despliegue real, la comunicación es limitada y cada dron debe poder actuar solo con su observación local (descentralización).

**La solución CTDE:**
* **Durante el entrenamiento:** el crítico (que evalúa las acciones) tiene acceso a la información global de todos los agentes. Esto permite hacer una evaluación precisa y resolver la no estacionariedad del entorno multi-agente.
* **Durante la ejecución:** cada actor (que decide la acción) solo usa su observación local. El sistema puede desplegarse sin comunicación permanente.

Esta es exactamente la arquitectura de NGASAC: el crítico centralizado recibe las observaciones y acciones conjuntas de todos los buscadores durante el entrenamiento, mientras que cada actor solo usa su observación local durante la ejecución.

### Capa 4 — Redes de atención sobre grafos: modelar la comunicación como aprendizaje
Aquí está la innovación técnica más importante de NGASAC en términos de comunicación. ¿Cómo representa el sistema las relaciones entre los drones, los obstáculos y el objetivo? La respuesta son las *Graph Attention Networks* (GAT), y en NGASAC se usa una versión más potente: *Multi-Head Graph Attention Networks* (MHGAT), inspiradas en Ben et al. (2024) [referencia 24 en NGASAC]: "Multi-head multi-order graph attention networks" (Applied Intelligence).

**¿Qué hace una GAT?**
Imagina que cada dron es un nodo en un grafo. La atención le permite a cada nodo preguntar a sus vecinos: "¿Qué información tuya es relevante para que yo tome mi próxima decisión?" En lugar de recibir la información de todos los vecinos con igual peso, el mecanismo de atención aprende a ponderar qué vecinos importan más en cada momento.

Matemáticamente, la actualización del nodo $i$ es:
$$h'_i = \sigma( \sum_j \alpha_{ij} \cdot W \cdot h_j )$$
Donde $\alpha_{ij}$ es el peso de atención del vecino $j$ hacia el nodo $i$, $W$ es una matriz de transformación aprendida, y $h_j$ es la representación del vecino $j$.

**¿Por qué "multi-head"?**
Con $H$ cabezas, el sistema aprende $H$ tipos diferentes de relaciones en paralelo. Una cabeza puede especializarse en la distancia al obstáculo más cercano, otra en la cobertura del área explorada, otra en la proximidad al evasor. Esto enriquece enormemente la representación. Como se explica en la documentación técnica: "Con $H$ cabezas, el nodo $i$ agrega información de sus vecinos de $H$ formas diferentes simultáneamente. Cada cabeza $h$ aprende su propio conjunto de parámetros, capturando distintos tipos de relaciones."

### Capa 5 — La estrategia de búsqueda por fases
Una de las contribuciones más prácticas de NGASAC es su estrategia de búsqueda por fases. En lugar de tener un único comportamiento, el enjambre adopta tres modos distintos según el estado del objetivo [Yang et al., 2025, pp. 8-9]:

1.  **Modo 1 — Búsqueda Cooperativa (Cooperative Search):** Cuando el objetivo no ha sido detectado todavía. Los buscadores se dispersan para maximizar la cobertura del área y reducir las zonas inciertas. La función de recompensa incentiva explorar terreno nuevo y mantener los campos de visión separados (para no duplicar cobertura).
2.  **Modo 2 — Seguimiento y Vigilancia (Tracking and Surveillance):** Cuando cualquier buscador detecta al evasor. Todos los buscadores convergen hacia el objetivo y trabajan juntos para mantenerlo en su campo de visión colectivo. La recompensa premia acercarse al objetivo y orientarse hacia él.
3.  **Modo 3 — Búsqueda Focalizada (Focused Search):** Cuando el evasor escapa del campo de visión de todos los buscadores. El sistema recuerda la última posición conocida $p_{lost}$ y el tiempo transcurrido $t_{lost}$. Calcula una región sospechosa de radio creciente (porque el evasor pudo moverse hasta $v_{max} \times (t - t_{lost})$ desde la última posición conocida) y concentra todos los buscadores en esa zona.

Este diseño resuelve un problema que pocos enfoques previos abordaban directamente: qué hacer cuando el objetivo desaparece.

### Capa 6 — El algoritmo SAC y su extensión multiagente
NGASAC se construye sobre *Soft Actor-Critic* (SAC) [Haarnoja et al., 2018, referencia 18]. SAC es un algoritmo actor-crítico que maximiza simultáneamente la recompensa acumulada y la entropía de la política:
$$\text{Objetivo} = \sum [ r_t + \alpha \cdot H(\pi(\cdot|s_t)) ]$$

Esto obliga al agente a explorar activamente, resolviendo el dilema exploración-explotación. SAC usa un doble crítico ($Q_1$ y $Q_2$, tomando siempre el mínimo) para reducir la sobreestimación del valor de las acciones, mecanismo estudiado por Ackermann et al. (2019) [referencia 21 en NGASAC]. Para extenderlo al escenario multi-agente, se aplica el paradigma CTDE: el crítico centralizado recibe las observaciones y acciones de todos los agentes, mientras el actor de cada agente solo usa su observación local.

### Capa 7 — Normalizing Flows: distribuciones de acción más expresivas
La segunda innovación técnica de NGASAC (además de la MHGAT) son los *Normalizing Flows* (NF), inspirados en Rezende y Mohamed (2015) [referencia 22 en NGASAC].

**¿Por qué son necesarios?**
Los actores estándar de SAC generan acciones muestreando de una distribución gaussiana. Pero la distribución gaussiana es unimodal: solo tiene un "pico". En un escenario de búsqueda cooperativa, puede que haya dos estrategias igualmente buenas (rodear por la izquierda o por la derecha), y una gaussiana no puede representar bien esa situación. Los NF transforman una distribución gaussiana simple en una distribución arbitrariamente compleja mediante una serie de transformaciones invertibles. Esto permite al actor representar distribuciones multimodales. La cadena de transformaciones planares produce:
$$z_0 \rightarrow [Flow_1] \rightarrow z_1 \rightarrow [Flow_2] \rightarrow z_2 \rightarrow \dots \rightarrow z_K \rightarrow \tanh \rightarrow \text{acción}$$
Con actualización del *log-probability* en cada paso para mantener la corrección estadística.

---

## PARTE III — SÍNTESIS: ¿DÓNDE ENCAJA NGASAC?

| Dimensión | Estado anterior | NGASAC |
| :--- | :--- | :--- |
| **Comunicación** | Perfecta (mayoría) o limitada (Fei 2022, Du 2021) | Perfecta (simplificación explícita) |
| **Planificación** | Global o por fases simples | Tres fases adaptativas con memoria de la última posición |
| **Observabilidad** | Completa (mayoría) | Parcial con sensor circular |
| **Espacio de acción** | Discreto o gaussiano | Continuo con Normalizing Flows |
| **Coordinación** | MLP o grafos simples | MHGAT (grafos con atención múltiple) |
| **Marco teórico** | MDP o POMDP simple | POMDP + CTDE + MASAC |

La contribución real de NGASAC es demostrar que con observabilidad parcial, estrategia de búsqueda por fases, y representación gráfica multi-cabeza, se puede superar significativamente a MASAC, MAPPO y MADDPG en entornos urbanos de baja altitud. Sus resultados de ablación [Yang et al., 2025, p. 26] cuantifican la contribución de cada componente: la MHGAT contribuye más a la mejora del rendimiento (3.4% en tasa de éxito) que los *Normalizing Flows* (2.5%), lo que sugiere que la representación de las relaciones espaciales entre los agentes es el factor más crítico para la coordinación efectiva en este problema.

### Referencias utilizadas
* **Yang, X.-X.; Yao, W.-Q.; Zhang, Y.; Yu, H.; Wang, C.** Multi-UAV Cooperative Search in Partially Observable Low-Altitude Environments Based on Deep Reinforcement Learning. *Drones*, 2025, 9, 825.
* **Haarnoja, T.; Zhou, A.; Abbeel, P.; Levine, S.** Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. *ICML* 2018.
* **Rezende, D.; Mohamed, S.** Variational Inference with Normalizing Flows. *ICML* 2015.
* **Ackermann, J. et al.** Reducing Overestimation Bias in Multiagent Domains Using Double Centralized Critics. 2019.
* **Luo, B. et al.** Survey on Multi-agent Reinforcement Learning for Control and Decision-making. *Acta Automatica Sinica*, 2025, 51(3): 510–539.
* **Ben, J. et al.** Multi-head multi-order graph attention networks. *Applied Intelligence*, 2024.
* **Fei, B. et al.** [Ref. 25] Autonomous cooperative search model for multi-UAV with limited communication network. *IEEE Internet of Things Journal*, 2022, 9, 19346–19361.
* **Gu, J. et al.** [Ref. 3] Multiple moving targets surveillance based on a cooperative network for multi-UAV. *IEEE Communications Magazine*, 2018, 56, 82–89.
* **Du, W. et al.** [Ref. 36] Cooperative pursuit of unauthorized UAVs in urban airspace via multi-agent reinforcement learning. *Transportation Research Part C*, 2021, 128, 103122.
* **Xing, X. et al.** [Ref. 14] Multi-UAV adaptive cooperative formation trajectory planning based on an improved MATD3. *IEEE Trans. Vehicular Technology*, 2024, 73, 12484–12499.
* **Meng, K. et al.** [Ref. 27] Evolutionary state estimation-based multi-strategy jellyfish search algorithm for multi-UAV cooperative path planning. *IEEE Trans. Intelligent Vehicles*, 2024.
* **Duan, H. et al.** [Ref. 4] Dynamic discrete pigeon-inspired optimization for multi-UAV cooperative search-attack mission planning. *IEEE Trans. Aerospace and Electronic Systems*, 2020, 57, 706–720.
* **Liu, D. et al.** [Ref. 5] Cooperative path optimization for multiple UAVs surveillance in uncertain environment. *IEEE Internet of Things Journal*, 2021.
* **Yu, Y.; Lee, S.** [Ref. 29] Efficient multi-UAV path planning for collaborative area search operations. *Applied Sciences*, 2023, 13, 8728.
* **Lau, B.P.L. et al.** [Ref. 13] Multi-AGV's temporal memory-based RRT exploration in unknown environment. *IEEE Robotics and Automation Letters*, 2022.
* **Chung, T.H.; Hollinger, G.A.; Isler, V.** [Ref. 8] Search and pursuit-evasion in mobile robotics: A survey. *Autonomous Robots*, 2011, 31, 299–316.