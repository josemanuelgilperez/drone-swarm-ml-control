# Estado del arte: De la IA a NGASAC

> Documento que cubre los fundamentos de inteligencia artificial, aprendizaje automático, redes neuronales, Reinforcement Learning, algoritmos Actor-Critic, RL multiagente y la arquitectura NGASAC para control cooperativo de drones.

---

## Índice

1. [Módulo 1 — ¿Qué es la IA? Tipos de aprendizaje automático](#módulo-1--qué-es-la-ia-tipos-de-aprendizaje-automático)
2. [Módulo 2 — Redes neuronales y Deep Learning](#módulo-2--redes-neuronales-y-deep-learning)
3. [Módulo 3 — Reinforcement Learning](#módulo-3--reinforcement-learning)
4. [Módulo 4 — Actor-Critic, DDPG y SAC](#módulo-4--actor-critic-ddpg-y-sac)
5. [Módulo 5 — Reinforcement Learning Multiagente (MARL)](#módulo-5--reinforcement-learning-multiagente-marl)
6. [Módulo 6 — NGASAC: El modelo completo](#módulo-6--ngasac-el-modelo-completo)
7. [Módulo 7 — Normalizing Flows y el Actor estocástico avanzado](#módulo-7--normalizing-flows-y-el-actor-estocástico-avanzado)
8. [Referencias completas](#referencias-completas)


---

## Módulo 1 — ¿Qué es la IA? Tipos de aprendizaje automático

### ¿Qué es la Inteligencia Artificial?

La Inteligencia Artificial (IA) es el campo de la informática que busca crear sistemas capaces de realizar tareas que, si las hiciera un humano, consideraríamos que requieren inteligencia. Ejemplos de estas tareas son reconocer caras en una foto, entender lenguaje natural, jugar al ajedrez, o controlar un dron para que evite obstáculos.

Dentro de la IA, el subcampo más importante y exitoso hoy en día es el **aprendizaje automático** (*Machine Learning* o ML). En lugar de programar reglas a mano, el aprendizaje automático permite que la máquina aprenda las reglas sola a partir de datos y experiencia.

### Los tres grandes tipos de aprendizaje automático

**Aprendizaje supervisado**: El sistema aprende a partir de ejemplos etiquetados. Se le muestran miles de pares (entrada, respuesta correcta) y el sistema aprende a mapear entradas a salidas. Es el tipo más usado hoy en día para tareas como reconocimiento de imágenes o traducción automática. Cubierto en profundidad en Bishop (2006).

**Aprendizaje no supervisado**: No hay etiquetas. El sistema recibe datos en bruto y trata de encontrar estructura por sí solo, como agrupar usuarios por comportamiento o reducir la complejidad de datos. Explorado en trabajos como Kingma & Welling (2013).

**Aprendizaje por refuerzo (RL)**: Un agente aprende a actuar en un entorno mediante prueba y error. Cuando hace algo bueno recibe una recompensa positiva; cuando hace algo malo, negativa. Con el tiempo aprende a maximizar la recompensa total acumulada. Este es el paradigma central que usaremos para llegar hasta NGASAC.

### ¿Por qué el RL es especial?

Lo que distingue al RL de los demás es que **no necesita respuestas correctas preestablecidas**. El agente explora, comete errores, y aprende de las consecuencias de sus propias acciones. Esto lo hace ideal para problemas donde no sabemos de antemano cuál es la estrategia óptima, como controlar múltiples drones que tienen que buscar objetivos de forma cooperativa, que es exactamente el problema que NGASAC resuelve.

### Referencias del Módulo 1

- Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill. 
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. 
- Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2ª ed.). MIT Press. 
- Nguyen, T. T. et al. (2020). *Deep Reinforcement Learning for Multiagent Systems: A Review of Challenges, Solutions, and Applications*. 

---

## Módulo 2 — Redes neuronales y Deep Learning

### ¿Qué es una neurona artificial?

El cerebro humano tiene miles de millones de neuronas conectadas entre sí. Los científicos se inspiraron en esto para crear la neurona artificial: una función matemática que recibe varias entradas, cada una multiplicada por un **peso** (un número que indica cuánta importancia tiene esa entrada), las suma todas, y aplica una **función de activación** que decide cuánto se activa la neurona.

La fórmula básica de una neurona es:

$$\text{salida} = f(x_1 w_1 + x_2 w_2 + x_3 w_3 + b)$$

Los pesos son lo que el modelo aprende durante el entrenamiento. El sesgo (*bias*) es un término adicional que permite desplazar la función de activación.

### De una neurona a una red: el Deep Learning

Una sola neurona tiene capacidad limitada. Pero si conectas miles de neuronas en **capas**, obtienes algo mucho más poderoso: una **red neuronal profunda** (*deep neural network*). El término "deep" viene precisamente de apilar muchas capas.

La estructura típica es:

- **Capa de entrada**: recibe los datos en bruto (píxeles, sensores, posición del dron, etc.)
- **Capas ocultas**: extraen representaciones cada vez más abstractas de los datos
- **Capa de salida**: produce la predicción o decisión final

La información fluye de izquierda a derecha. Cada capa extrae características más abstractas que la anterior: si es una imagen, la primera capa puede detectar bordes, la segunda formas simples, la tercera objetos completos.

### ¿Cómo aprende una red? El entrenamiento

El entrenamiento es el proceso por el que la red ajusta sus pesos para volverse buena en su tarea:

1. **Paso hacia delante** (*forward pass*): los datos de entrada atraviesan la red y producen una predicción.
2. **Cálculo del error**: se compara la predicción con la respuesta correcta usando una **función de pérdida** (*loss function*). Cuanto mayor el error, mayor la pérdida.
3. **Retropropagación** (*backpropagation*): el error se propaga hacia atrás por la red, calculando cuánto ha contribuido cada peso al error mediante la regla de la cadena del cálculo diferencial.
4. **Actualización de pesos** (*gradient descent*): cada peso se ajusta un poquito en la dirección que reduce el error. El tamaño de ese ajuste lo controla el **learning rate** (tasa de aprendizaje).

Este ciclo se repite miles o millones de veces con distintos datos hasta que la red aprende bien la tarea.

### El tipo de red que más nos importa: el Actor-Critic

En el camino hacia NGASAC nos interesa especialmente una arquitectura llamada **Actor-Critic**, donde la red neuronal tiene dos componentes con funciones distintas:

- El **Actor** decide qué acción tomar (es la política del agente).
- El **Crítico** evalúa qué tan buena fue esa acción (estima el valor de una situación).

Esta distinción es fundamental y se verá en profundidad en el Módulo 4.

### Referencias del Módulo 2

- LeCun, Y., Bengio, Y. & Hinton, G. (2015). Deep learning. *Nature*, 521, 436–444. 
- Lillicrap, T. P. et al. (2016). *Continuous Control with Deep Reinforcement Learning* (DDPG). ICLR. 
- Haarnoja, T. et al. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. ICML. 

---

## Módulo 3 — Reinforcement Learning

### La idea central: aprender por experiencia

El Reinforcement Learning es el paradigma en el que un agente aprende a actuar en un entorno mediante prueba y error. Igual que una persona aprende a montar en bici sin un manual de instrucciones, el agente prueba acciones, observa las consecuencias, y con el tiempo aprende qué hacer en cada situación.

### El framework MDP: los cuatro elementos fundamentales

El marco matemático del RL se llama **Proceso de Decisión de Markov** (MDP), y tiene cuatro elementos:

**Estado (s)**: todo lo que el agente puede observar del mundo en un momento dado. En el caso de un dron, podría ser su posición, velocidad, y lo que ven sus sensores.

**Acción (a)**: lo que el agente puede hacer. Para un dron, podría ser cambiar la velocidad de los rotores en distintas direcciones.

**Recompensa (r)**: una señal numérica que el entorno da al agente después de cada acción. Positiva si hizo algo útil (encontró un objetivo), negativa si hizo algo malo (chocó con un obstáculo).

**Factor de descuento (γ, gamma)**: un número entre 0 y 1 que indica cuánto valora el agente las recompensas futuras frente a las inmediatas. Si γ = 0, solo le importa el presente. Si γ = 0.99, también piensa en el largo plazo.

El ciclo que se repite continuamente es:

1. El agente observa el estado actual $s_t$.
2. Elige una acción $a_t$ según su política $\pi$.
3. El entorno responde con una recompensa $r_t$ y el nuevo estado $s_{t+1}$.
4. El agente actualiza su política y repite el proceso.

### La política: el cerebro del agente

El objetivo del agente es aprender una **política** (π, *pi*), que es una función que le dice qué acción tomar en cada estado:

```
π(s) → a : dado el estado s, elige la acción a
```

El agente quiere encontrar la política óptima π\*, aquella que maximiza la **recompensa total acumulada** a lo largo del tiempo, teniendo en cuenta el descuento γ. A esta cantidad acumulada se la llama **retorno** (G).

### Las tres grandes familias de algoritmos RL

**Métodos basados en valor**: el agente aprende a estimar cuán bueno es estar en un estado (función V) o cuán buena es una acción en un estado (función Q). La acción que elige es siempre la que tiene mayor valor Q. Funcionan bien con acciones discretas, pero mal con acciones continuas.

**Métodos basados en política**: en lugar de estimar valores, el agente aprende directamente la política π. Son mejores para espacios de acción continuos, pero aprenden lento y con mucha varianza.

**Actor-Critic**: la familia más poderosa, que combina lo mejor de ambos mundos. Un componente (el Actor) aprende la política; otro (el Crítico) aprende a evaluar cuán buena es esa política. Se retroalimentan mutuamente y aprenden de forma más estable y eficiente. Esta es la familia a la que pertenece SAC, y por tanto a la que pertenece NGASAC.

### El reto de la exploración vs. explotación

Uno de los problemas más importantes del RL es el **dilema exploración-explotación**: el agente tiene que decidir constantemente entre hacer lo que ya sabe que funciona (explotar su conocimiento actual) o probar cosas nuevas que podrían ser mejores o peores (explorar). SAC resuelve este dilema de forma elegante mediante la entropía de la política, algo que se ve en detalle en el Módulo 4.

### El problema del espacio continuo de acciones

Un dron no elige entre cuatro botones. Controla motores con valores de empuje que van de 0 a 100% de forma continua. Esto hace que los métodos clásicos de RL no funcionen directamente, ya que no se puede calcular el máximo de Q(s,a) cuando hay infinitas acciones posibles. Este problema es el que motivó el desarrollo de DDPG y SAC.

### Referencias del Módulo 3

- Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2ª ed.). MIT Press. 
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. 
- Lillicrap, T. P. et al. (2016). *Continuous Control with Deep Reinforcement Learning*. ICLR. 
- Zhang, K. et al. (2021). *Survey on Multiagent Reinforcement Learning for Control and Decision-making*. 

---

## Módulo 4 — Actor-Critic, DDPG y SAC

### DDPG: el primer Actor-Critic para control continuo

En 2016, Lillicrap et al. publicaron **DDPG** (*Deep Deterministic Policy Gradient*), el primer algoritmo que combinó redes neuronales profundas con el paradigma Actor-Critic para resolver problemas de control continuo de forma práctica. DDPG tiene cuatro redes neuronales trabajando simultáneamente:

- **Actor principal** π(s|θᵃ): decide la acción a = π(s) para cada estado observado.
- **Crítico principal** Q(s,a|θᵠ): evalúa cuán buena es la acción tomada por el Actor.
- **Actor objetivo** π′: una copia lenta del Actor principal, usada para calcular objetivos estables.
- **Crítico objetivo** Q′: una copia lenta del Crítico principal, también para estabilidad.

Las dos innovaciones clave de DDPG son:

**Replay Buffer**: almacena experiencias pasadas de la forma (s, a, r, s′) y el agente aprende de muestras aleatorias de ellas. Esto rompe la correlación temporal entre datos consecutivos que desestabilizaría el entrenamiento.

**Redes objetivo** (*target networks*): las copias de Actor y Crítico se actualizan lentamente mediante una tasa τ (actualización suave), lo que da estabilidad a los objetivos de aprendizaje. Sin esto, los objetivos de entrenamiento cambian demasiado rápido y el aprendizaje diverge.

Sin embargo, DDPG tiene problemas serios: tiende a sobreestimar el valor de las acciones, es muy sensible a los hiperparámetros, explora poco (usa ruido añadido artificialmente), y es inestable en entornos complejos.

### SAC: Soft Actor-Critic, el estado del arte

**SAC** (*Soft Actor-Critic*), de Haarnoja et al. (2018), es el algoritmo en el que se basa directamente NGASAC. SAC introduce una idea brillante: añadir la **entropía de la política** como parte del objetivo a maximizar.

El objetivo de SAC es:


$$\text{Objetivo SAC} = \sum_{t} [r_t + \alpha \cdot \mathcal{H}(\pi(\cdot|s_t))]$$


Donde H es la entropía de la política y α (temperatura) controla cuánto pesa la entropía frente a la recompensa. En lugar de buscar solo maximizar la recompensa, SAC maximiza simultáneamente la recompensa y la aleatoriedad de la política.

**¿Por qué la entropía es útil?** La entropía mide cuán impredecible o variada es la política. Al maximizarla, SAC obliga al agente a seguir explorando incluso cuando ya conoce buenas soluciones, lo que produce políticas más robustas y generalizables. Esto resuelve de forma elegante y automática el dilema exploración-explotación.

### Las diferencias clave entre DDPG y SAC

| Aspecto | DDPG | SAC |
|---|---|---|
| Tipo de actor | Determinista (acción fija) | Estocástico (distribución de acciones) |
| Exploración | Ruido manual añadido | Máxima entropía automática |
| Número de críticos | Uno | Dos (doble crítico) |
| Temperatura α | No aplica | Ajustable automáticamente |
| Estabilidad | Sensible a hiperparámetros | Robusto y estable |
| Sobreestimación Q | Frecuente | Reducida por doble crítico |

### La arquitectura de SAC: tres componentes principales

SAC usa tres redes neuronales. Además, para reducir la sobreestimación que sufría DDPG, utiliza el truco del **doble crítico**: entrena dos redes Q independientes (Q₁ y Q₂) y siempre usa el mínimo de las dos estimaciones para actualizar el Actor. Esto produce políticas más conservadoras y realistas.

El Actor de SAC es **estocástico**: no devuelve una acción fija, sino una distribución de probabilidad sobre las acciones posibles. En la práctica, el Actor genera una distribución gaussiana para cada dimensión de la acción, y luego muestrea de ella. Esto es lo que permite maximizar la entropía.

SAC es hoy en día el algoritmo de referencia para control continuo de un solo agente. Es eficiente en muestras, estable, y funciona bien sin ajuste fino de hiperparámetros. Por todo esto, los autores de NGASAC lo eligieron como base para escalar al escenario multiagente.

### Referencias del Módulo 4

- Lillicrap, T. P. et al. (2016). *Continuous Control with Deep Reinforcement Learning*. ICLR. 
- Haarnoja, T. et al. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. ICML. 
- Ackermann, J. et al. (2019). *Reducing Overestimation Bias in Multiagent Domains Using Double Centralized Critics*. 

---

## Módulo 5 — Reinforcement Learning Multiagente (MARL)

### ¿Por qué el multiagente es un problema diferente?

Cuando hay varios agentes aprendiendo simultáneamente en el mismo entorno, aparecen dos problemas fundamentales que no existían en el caso de un solo agente:

**No estacionariedad**: En RL de un agente, el entorno sigue reglas fijas. Pero si hay cinco drones aprendiendo a la vez, el entorno desde el punto de vista de cada dron cambia constantemente porque los otros también están modificando su comportamiento. Esto viola los supuestos matemáticos del MDP estándar y hace que los algoritmos de un solo agente se vuelvan inestables.

**Explosión combinatoria**: Si un agente tiene 6 acciones posibles y añades un segundo agente, el espacio de acciones conjunto pasa de 6 a 36. Con diez agentes, se vuelve astronómicamente grande e imposible de explorar directamente.

### La solución estándar: CTDE

La solución adoptada por la mayor parte del campo se llama **CTDE** (Centralised Training, Decentralised Execution), o "entrenamiento centralizado, ejecución descentralizada":

- **Durante el entrenamiento**: el Crítico de cada agente tiene acceso a la información global (estados y acciones de todos los agentes), lo que le permite hacer evaluaciones precisas y resolver la no estacionariedad.
- **Durante la ejecución real**: cada agente solo usa su propia observación local para decidir qué hacer. El sistema puede desplegarse en entornos donde los agentes no pueden comunicarse, pero ha aprendido a coordinarse bien.

### Tipos de relaciones entre agentes

**Cooperativo**: todos los agentes comparten la misma recompensa. Si la flota cumple el objetivo, todos ganan; si no, todos pierden. NGASAC trabaja en este escenario.

**Competitivo**: las recompensas son opuestas (juego de suma cero). Lo que gana un agente lo pierde otro.

**Mixto**: los agentes cooperan dentro de su equipo pero compiten contra otros equipos.

### El problema de la asignación de crédito

En un equipo cooperativo surge un problema delicado: si cinco drones trabajan juntos y al final reciben una recompensa compartida, ¿cómo sabe cada dron qué parte de esa recompensa fue mérito suyo? A esto se le llama el **problema de asignación de crédito** (*credit assignment problem*), y es uno de los retos fundamentales del MARL cooperativo.

### El papel de los grafos: modelar la comunicación

En una flota de drones reales, no todos los drones pueden comunicarse con todos en todo momento. La comunicación depende de la distancia y las limitaciones del hardware. Los **grafos** son la herramienta matemática que permite representar quién puede hablar con quién:

- **Nodo**: cada dron, con su estado local
- **Arista**: canal de comunicación entre dos drones suficientemente cercanos
- **Sin arista**: dos drones fuera de rango de comunicación mutuo

La topología del grafo cambia continuamente porque los drones se mueven. Necesitamos un tipo de red neuronal capaz de procesar esta estructura variable. La respuesta son las Graph Attention Networks (GAT), componente diferencial de NGASAC.

### El paradigma de observabilidad parcial

NGASAC trabaja en un entorno de **observabilidad parcial**: cada dron solo conoce lo que perciben sus propios sensores (posición, velocidad, objetivos cercanos, información de vecinos en el grafo). Nadie tiene una visión completa del campo de operaciones. Esto hace el problema significativamente más difícil, pero también mucho más realista.

### Referencias del Módulo 5

- Nguyen, T. T. et al. (2020). *Deep Reinforcement Learning for Multiagent Systems: A Review*. IEEE Transactions on Cybernetics. 
- OroojlooyJadid, A. & Hajinezhad, D. (2019). *A Review of Cooperative Multi-Agent Deep Reinforcement Learning*. 
- Zhang, K. et al. (2021). *Survey on Multiagent Reinforcement Learning for Control and Decision-making*. 
- Zhao, W. et al. (2023). *Multi-UAV Cooperative Search in Partially Observable Low-Altitude Airspace*. 

---

## Módulo 6 — NGASAC: El modelo completo

### El problema que NGASAC resuelve

El escenario es el siguiente: una flota de drones autónomos debe cubrir y explorar un área de baja altitud de forma cooperativa, con observabilidad parcial, comunicación limitada por distancia, y acciones continuas (velocidad, dirección). Los métodos anteriores fallaban porque ninguno resolvía simultáneamente los cuatro retos:

1. **Acción continua**: velocidad y ángulo no son discretos → SAC lo resuelve
2. **Multiagente**: N drones cooperando simultáneamente → MARL + CTDE lo resuelve
3. **Grafos dinámicos**: los vecinos cambian con el movimiento → GAT lo resuelve
4. **Observabilidad parcial**: cada dron ve solo su entorno → la arquitectura descentralizada lo resuelve

NGASAC ensambla los cuatro en una sola arquitectura.

### El ingrediente nuevo: Graph Attention Networks (GAT)

Una GAT es un tipo especial de red neuronal que opera sobre grafos. La idea central es que cada nodo (dron) actualiza su representación interna agregando información de sus vecinos, pero **no todos los vecinos pesan igual**: la red aprende a prestar más atención a los vecinos más relevantes en cada momento.

La fórmula de actualización de un nodo es:

$$\vec{h}'_i = \sigma \left( \sum_{j \in \mathcal{N}_i} \alpha_{ij} \mathbf{W} \vec{h}_j \right)$$

Donde αᵢⱼ es el peso de atención del vecino j hacia el nodo i, W es una matriz de transformación aprendida, hⱼ es la representación actual del vecino j, y σ es una función de activación.

Los pesos de atención αᵢⱼ se calculan comparando las representaciones del nodo i y el vecino j mediante una pequeña red neuronal, y se normalizan con softmax para que sumen 1.

#### GAT Multihead Multiorder en NGASAC

La versión que usa NGASAC, descrita en el paper *Multihead Multiorder Graph Attention Networks*, extiende la GAT estándar en dos direcciones:

- **Multihead**: calcula varios conjuntos de pesos de atención en paralelo (como mirar a los vecinos desde distintos ángulos) y concatena o promedia los resultados. Esto enriquece la representación capturada.
- **Multiorder**: no solo agrega información de vecinos directos (orden 1) sino también de vecinos de vecinos (orden 2), capturando relaciones a mayor distancia en el grafo sin necesidad de comunicación directa.

### La arquitectura completa de NGASAC

NGASAC combina tres módulos principales siguiendo el paradigma CTDE:

#### Módulo 1 — GAT (compartido por Actor y Crítico)

El grafo de drones entra en el módulo GAT. Para cada dron i, la GAT calcula una **representación enriquecida** zᵢ que combina:

- El estado local propio del dron i
- La información ponderada de todos sus vecinos actuales en el grafo

Esta representación zᵢ captura tanto el estado individual del dron como el contexto de su entorno social inmediato.

#### Módulo 2 — Actor SAC descentralizado

El Actor recibe zᵢ y produce una distribución de probabilidad sobre las acciones posibles del dron i. Es completamente descentralizado: en ejecución, cada dron solo necesita su propia observación y la información de sus vecinos cercanos para actuar.

El Actor es estocástico (hereda de SAC): muestrea acciones de una distribución gaussiana, lo que implementa el principio de máxima entropía de forma natural.

#### Módulo 3 — Crítico centralizado doble

El Crítico recibe el estado global de todos los drones durante el entrenamiento: Q(s₁...sₙ, a₁...aₙ). Esto resuelve la no estacionariedad porque el Crítico puede evaluar correctamente el valor de las acciones conjuntas teniendo en cuenta todo el sistema.

Se usan dos redes Crítico independientes (Q₁ y Q₂), tomando siempre el mínimo de las dos estimaciones para actualizar el Actor. Esto reduce la sobreestimación del valor, mecanismo estudiado en detalle en el paper *Reducing Overestimation Bias in Multiagent Domains Using Double Centralized Critics*.

### Flujo completo de NGASAC

**Durante el entrenamiento:**

1. El estado de cada dron y las conexiones del grafo entran en el módulo GAT
2. La GAT calcula la representación enriquecida zᵢ para cada dron
3. El Actor usa zᵢ para generar una distribución de acciones y muestrea aᵢ
4. El Crítico recibe el estado global completo y evalúa la acción conjunta
5. El gradiente del Crítico se propaga de vuelta al Actor y a través de la GAT
6. La GAT aprende qué vecinos son relevantes para maximizar la recompensa colectiva

**Durante la ejecución real:**

1. Cada dron observa su entorno local sᵢ
2. Agrega información de los vecinos en rango a través de la GAT local
3. El Actor decide la acción aᵢ usando solo zᵢ
4. El Crítico no se usa; el sistema es completamente distribuido

### Las tres innovaciones clave de NGASAC

**Atención sobre el grafo de comunicación**: la GAT aprende automáticamente a qué vecinos prestar más atención según el contexto de la tarea. Un dron que cubre una zona ya explorada importa menos que uno que está descubriendo territorio nuevo. Esto va más allá de simplemente promediar la información de los vecinos.

**Entropía máxima en entorno multiagente**: SAC usa el principio de máxima entropía para un agente. NGASAC lo extiende al caso multiagente: cada dron mantiene una política estocástica que maximiza su propia entropía, produciendo comportamientos colectivos más diversos y robustos. En búsqueda cooperativa, la diversidad de trayectorias evita que varios drones exploren las mismas zonas.

**Crítico centralizado con doble red**: el Crítico centralizado ve el estado global durante el entrenamiento, resolviendo la no estacionariedad del MARL. Además, hereda el truco del doble crítico de SAC, que reduce la sobreestimación del valor de las acciones conjuntas.


### Referencias del Módulo 6

- Zhao, W. et al. (2023). *Multi-UAV Cooperative Search in Partially Observable Low-Altitude Airspace Using NGASAC*. 
- Veličković, P. et al. (2018). *Graph Attention Networks*. ICLR. 
- Kipf, T. N. & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks*. ICLR. 
- Ben, J. et al. (2024). *Multi-head multi-order graph attention networks*. Applied Intelligence, 54, 8092–8107.
- Rezende, D. & Mohamed, S. (2015). *Variational Inference with Normalizing Flows*. ICML. 
- Ackermann, J. et al. (2019). *Reducing Overestimation Bias in Multiagent Domains Using Double Centralized Critics*. 

---

## Módulo 7 — Normalizing Flows y el Actor estocástico avanzado

### El problema de partida: ¿por qué una gaussiana no basta?

En SAC el Actor es estocástico: no devuelve una acción fija sino una **distribución de probabilidad** sobre las acciones posibles. La implementación más sencilla es usar una distribución **gaussiana** (una campana de probabilidad) para cada dimensión de la acción.

El problema es que una gaussiana tiene forma fija: es simétrica, unimodal, y no puede representar distribuciones complejas. Pero en la realidad, la distribución óptima de acciones para un dron en una situación dada puede ser **multimodal** (hay dos estrategias igualmente buenas), **asimétrica** (se prefieren más las acciones positivas que las negativas), o tener forma irregular. Forzar al Actor a usar siempre una gaussiana limita la calidad de la política aprendida.

La solución que proponen Rezende & Mohamed (2015) en el paper *Variational Inference with Normalizing Flows* son los **flujos normalizadores** (*Normalizing Flows*).

### ¿Qué es un Normalizing Flow?

Un Normalizing Flow describe la **transformación de una distribución de probabilidad** a través de una secuencia de transformaciones invertibles. La idea es transformar una distribución simple (como una gaussiana) en una distribución arbitrariamente compleja aplicando K transformaciones una tras otra:

$$z_K = f_K(f_{K-1}(\dots f_1(z_0)\dots))$$

Partimos de z₀ con distribución simple q₀ (normalmente N(0,I)). Cada transformación fₖ deforma la distribución: puede estirarla, comprimirla, doblarla, o hacerla multimodal. Al final del flujo obtenemos una distribución q_K que puede ser arbitrariamente compleja.

La clave matemática es que podemos calcular exactamente la **log-probabilidad** de cualquier punto en la distribución final mediante la regla del cambio de variable:

$$\ln q_K(z_K) = \ln q_0(z_0) - \sum_{k=1}^{K} \ln \left| \det \frac{\partial f_k}{\partial z_k} \right|$$

El término $\det \frac{\partial f_k}{\partial z_k}$ es el determinante del Jacobiano de cada transformación: mide cuánto "estira" o "comprime" la transformación el espacio de probabilidad. Para que el flujo sea computable en la práctica, Rezende & Mohamed (2015) proponen dos familias de transformaciones con determinante calculable en tiempo lineal O(D):

**Flujos planares**: $$f(\mathbf{z}) = \mathbf{z} + \mathbf{u} \cdot h(\mathbf{w}^\top \mathbf{z} + b)$$, que contraen o expanden la densidad en la dirección perpendicular al hiperplano w·z + b = 0.

**Flujos radiales**: $$f(\mathbf{z}) = \mathbf{z} + \beta \cdot h(\alpha, r) \cdot (\mathbf{z} - \mathbf{z}_0)$$, que aplican contracciones y expansiones alrededor de un punto de referencia z₀.

Aumentando el número K de transformaciones, la distribución resultante puede volverse arbitrariamente compleja. Los experimentos del paper demuestran que flujos de longitud K=32 consiguen aproximar distribuciones bimodales y con periodicidad que serían imposibles de capturar con una gaussiana simple.

### El truco de la reparametrización: por qué se puede entrenar con backpropagation

Cuando el Actor muestrea una acción de una distribución, esa operación de muestreo normalmente **bloquea el gradiente**: no puedes propagar el error hacia atrás a través de una muestra aleatoria.

La solución es el **truco de la reparametrización** (*reparameterization trick*): en lugar de muestrear directamente de N(μ, σ²), muestreamos de N(0,1) y luego transformamos:

$$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \quad \text{donde } \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})$$

Ahora el gradiente puede fluir a través de μ y σ, porque ε no tiene parámetros que aprender. Los Normalizing Flows extienden este mismo truco: en lugar de una única transformación afín, aplican K transformaciones invertibles y diferenciables, de modo que el gradiente puede propagarse por toda la cadena hasta la red neuronal que genera los parámetros del flujo. Esto permite entrenar todo el sistema de extremo a extremo con backpropagation estándar.

### Cómo encaja el Normalizing Flow dentro de NGASAC

En NGASAC, el flujo normalizador vive **dentro del módulo Actor**. El flujo completo desde la observación hasta la acción tiene los pasos siguientes:

1. La representación enriquecida zᵢ producida por la GAT alimenta una red neuronal.
2. La red neuronal genera los parámetros μ₀, σ₀ de una distribución gaussiana base q₀.
3. El flujo normalizador aplica K transformaciones f₁→f₂→…→f_K sobre una muestra de q₀.
4. La muestra transformada z_K es la acción aᵢ final del dron.

Dado que todas las transformaciones son diferenciables, el gradiente que llega del Crítico se propaga hacia atrás a través del flujo, de la red neuronal base, y hasta la GAT, actualizando todos los parámetros del sistema de forma conjunta.

### Resumen: qué aporta cada componente a NGASAC

| Componente | Problema que resuelve | Fuente |
|---|---|---|
| SAC base (Actor + entropía + doble crítico) | Control continuo con exploración automática para un agente | Haarnoja et al. (2018) |
| Replay Buffer + redes objetivo | Estabilidad del entrenamiento | Lillicrap et al. (2016) |
| GAT multihead multiorder | Agregación de info de vecinos con atención aprendida | Multihead Multiorder GAT |
| CTDE + crítico centralizado doble | No estacionariedad y sobreestimación en MARL | Ackermann et al. (2019) |
| Normalizing Flows | Distribuciones de acciones multimodales y asimétricas | Rezende & Mohamed (2015) |

Los Normalizing Flows son el ingrediente que eleva la calidad del Actor de NGASAC de "funcional" a "óptimo". Sin ellos, el Actor puede aprender políticas buenas pero limitadas por la forma gaussiana. Con ellos, puede representar exactamente la distribución de acciones que maximiza la recompensa y la entropía, por compleja que sea esa distribución.

### Referencias del Módulo 7

- Rezende, D. J. & Mohamed, S. (2015). Variational Inference with Normalizing Flows. *Proceedings of the 32nd International Conference on Machine Learning (ICML)*. 
- Kingma, D. P. & Welling, M. (2014). Auto-Encoding Variational Bayes. ICLR. 
- Haarnoja, T. et al. (2018). *Soft Actor-Critic*. ICML. 


---

## Referencias completas

### Artículos de investigación — archivos iniciales

- Zhao, W. et al. (2023). *Multi-UAV Cooperative Search in Partially Observable Low-Altitude Airspace*. 
- Haarnoja, T., Zhou, A., Abbeel, P. & Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. *Proceedings of the 35th International Conference on Machine Learning (ICML)*. 
- Lillicrap, T. P., Hunt, J. J., Pritzel, A., Heess, N., Erez, T., Tassa, Y., Silver, D. & Wierstra, D. (2016). Continuous Control with Deep Reinforcement Learning. *International Conference on Learning Representations (ICLR)*. 
- Ackermann, J. et al. (2019). Reducing Overestimation Bias in Multiagent Domains Using Double Centralized Critics. 
- Zhang, K. et al. (2021). *Survey on Multiagent Reinforcement Learning for Control and Decision-making*. 
- Rezende, D. J. & Mohamed, S. (2015). Variational Inference with Normalizing Flows. *Proceedings of the 32nd International Conference on Machine Learning (ICML)*. 
- Ben, J. et al. (2024). *Multi-head multi-order graph attention networks (Applied Intelligence, 54, 8092–8107)*. .

### Libros y artículos de referencia general

- Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2ª ed.). MIT Press.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
- Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill.
- LeCun, Y., Bengio, Y. & Hinton, G. (2015). Deep learning. *Nature*, 521, 436–444.
- Mnih, V., Kavukcuoglu, K., Silver, D. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P. & Bengio, Y. (2018). Graph Attention Networks. *International Conference on Learning Representations (ICLR)*.
- Kipf, T. N. & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *International Conference on Learning Representations (ICLR)*.
- Nguyen, T. T., Nguyen, N. D. & Nahavandi, S. (2020). Deep Reinforcement Learning for Multiagent Systems: A Review of Challenges, Solutions, and Applications. *IEEE Transactions on Cybernetics*, 50(9), 3826–3839.
- OroojlooyJadid, A. & Hajinezhad, D. (2019). A Review of Cooperative Multi-Agent Deep Reinforcement Learning. *arXiv:1908.03963*.

---
