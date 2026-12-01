# Computer Hardware and AI Infrastructure

## A 5-Lesson Learning Guide --- Beginner to AI Data Centers

**Audience:** Beginner-to-intermediate AI/ML engineering students\
**Goal:** Understand how a computer works, how its main hardware
components cooperate, and how GPUs, CUDA, GPU clusters, and AI data
centers make large-scale AI possible.

------------------------------------------------------------------------

## How to use this guide

For each lesson:

1.  Read the concepts in order.
2.  Explain each concept in your own words.
3.  Draw the simple diagrams in your notes.
4.  Complete the review questions before moving on.

You do not need to memorize every specification. Focus on what each
component does, why it matters, and how the components work together.

# Lesson 1 --- Computer Fundamentals and the CPU

## 1. What is computer hardware?

**Hardware** means the physical parts of a computer that you can touch.

Examples:

-   CPU --- Central Processing Unit
-   RAM --- Random Access Memory
-   Motherboard
-   SSD and HDD
-   GPU --- Graphics Processing Unit
-   Power Supply Unit (PSU)
-   Cooling system

**Software** is the set of programs and instructions that tell the
hardware what to do. The operating system, browser, Python, and
machine-learning libraries are software.

A computer works because hardware and software cooperate.

## 2. What happens when a computer runs a program?

A simplified process:

1.  You start a program.
2.  The operating system loads the required program data from storage
    into RAM.
3.  The CPU reads and executes instructions.
4.  The CPU and other devices move data as needed.
5.  The result is displayed, saved, or sent to another device.

The CPU does not work alone. It depends on memory, storage, the
motherboard, and other components.

## 3. CPU --- Central Processing Unit

The **CPU is the main general-purpose processor** of a computer. It
executes program instructions and coordinates many computer operations.

Think of it as a worker that can perform a wide variety of tasks, one
instruction or group of instructions at a time.

### Main CPU concepts

-   **Core:** An independent processing unit inside the CPU. More cores
    can help a computer work on more tasks at the same time.
-   **Thread:** A sequence of instructions scheduled for execution. Some
    CPUs support simultaneous multithreading, allowing a core to manage
    more than one hardware thread.
-   **Clock speed:** The number of clock cycles per second, measured in
    hertz (Hz), commonly gigahertz (GHz). Clock speed is not a direct
    measure of overall performance.
-   **Cache:** Very fast, small memory located in or close to the CPU.
    It keeps frequently needed data close to the processor.
-   **Instruction set architecture (ISA):** The set of instructions a
    processor understands, such as x86-64 or ARM.
-   **TDP / power limits:** Power and thermal design figures used to
    describe or manage a processor's expected heat and power behavior.
    They are not always equal to actual power consumption.

### CPU cache levels

  Cache   General idea
  ------- ---------------------------------------------------------
  L1      Very small and usually the fastest
  L2      Larger than L1, usually slower
  L3      Often shared by CPU cores, larger but slower than L1/L2

The CPU checks its cache before requesting data from RAM. This can
reduce waiting time.

## 4. What is the motherboard?

The **motherboard** is the main circuit board connecting the computer's
components.

It provides connections for:

-   CPU socket
-   RAM slots
-   SSD and HDD interfaces
-   GPU and expansion slots
-   Power connectors
-   USB, network, and audio connections

The motherboard also contains firmware and controllers that help
initialize and coordinate hardware.

## 5. Other essential components

### Power Supply Unit (PSU)

The PSU converts electricity from the wall into the electrical power
used by computer components. A system needs a suitable PSU with enough
capacity and the correct connectors.

### Cooling system

CPUs and GPUs produce heat. Cooling systems move that heat away using:

-   Heat sinks
-   Fans
-   Thermal paste
-   Liquid-cooling systems in some computers

If a processor becomes too hot, it may reduce its speed to protect
itself. This is called **thermal throttling**.

### Network Interface Card (NIC)

A NIC connects a computer to a network through Ethernet or Wi-Fi.
Servers and AI clusters depend on fast, reliable networking to exchange
data.

## 6. How the components cooperate

``` text
             User / Program
                   |
             Operating System
                   |
                  CPU
              /    |    \
           RAM   Cache  GPU
            |             |
       SSD / HDD       GPU Memory
```

This is a simplified conceptual diagram. Real computers have additional
controllers and connections.

## Quick review

1.  What is the difference between hardware and software?
2.  What is the CPU responsible for?
3.  What is the difference between a CPU core and a thread?
4.  Why does a CPU have cache?
5.  What does the motherboard connect?
6.  What can happen when a CPU overheats?

------------------------------------------------------------------------

# Lesson 2 --- RAM, Storage, and Data Movement

## 1. RAM --- Random Access Memory

**RAM is the computer's short-term working memory.** Programs and data
currently in use are placed in RAM so the CPU can access them quickly.

Example: When you open a large dataset in Python, the data may be loaded
into RAM for processing.

### Important RAM concepts

-   **Volatile memory:** RAM normally loses its contents when power is
    turned off.
-   **Capacity:** Measured in GB. More capacity allows more data and
    programs to stay in memory.
-   **Speed / bandwidth:** Describes how quickly data can be
    transferred.
-   **Latency:** The delay before a memory operation begins returning
    data.
-   **Channels:** Multiple memory channels can increase the amount of
    data transferred between RAM and the CPU.
-   **DDR generation:** Examples include DDR4 and DDR5. The motherboard
    and CPU must support the memory type.

### Why RAM capacity matters

If a program needs more memory than is available, the operating system
may move some memory pages to storage. This is called **paging** or
**swapping**.

Storage is much slower than RAM, so heavy swapping can make a computer
feel extremely slow.

## 2. SSD --- Solid State Drive

An **SSD is long-term storage** that saves files even when the computer
is turned off.

It uses flash memory and has no spinning disk.

Advantages:

-   Fast file access
-   Fast system startup
-   No moving mechanical parts
-   Usually lower access latency than an HDD

### SSD types and connections

-   **SATA SSD:** Uses the SATA interface. Usually slower than modern
    NVMe SSDs.
-   **NVMe SSD:** Uses the NVMe protocol, commonly over PCIe. It can
    provide much higher performance.
-   **M.2:** A physical form factor. An M.2 drive can use SATA or NVMe,
    so M.2 does not automatically mean NVMe.

## 3. HDD --- Hard Disk Drive

An **HDD stores data magnetically** on rotating disks (platters). A
moving read/write head accesses the data.

Advantages:

-   Often cheaper per gigabyte
-   Useful for large file collections and backups

Disadvantages:

-   Slower random access than SSDs
-   Has moving mechanical parts
-   More sensitive to physical shock

## 4. RAM vs SSD vs HDD

  -----------------------------------------------------------------------
  Feature           RAM               SSD               HDD
  ----------------- ----------------- ----------------- -----------------
  Main purpose      Active working    Long-term storage Long-term storage
                    memory                              

  Keeps data        No                Yes               Yes
  without power?                                        

  Typical speed     Very fast         Fast              Slower

  Moving parts?     No                No                Yes

  Common use        Running programs  OS, apps,         Archives, large
                    and datasets      projects          files, backups
  -----------------------------------------------------------------------

Do not compare these components only by their capacity. They have
different jobs.

## 5. Memory hierarchy

A computer uses different types of memory because no single type is
simultaneously the fastest, largest, and cheapest.

A simplified hierarchy:

``` text
Fastest, smallest, most expensive per byte
                 CPU Registers
                      |
                   CPU Cache
                      |
                     RAM
                      |
                 SSD / NVMe
                      |
                     HDD
Slowest, often largest, cheapest per byte
```

This is a general guide, not a precise performance ranking for every
device.

## 6. What is bandwidth?

**Bandwidth** is the amount of data that can be transferred in a period
of time.

For example, memory bandwidth is often measured in GB/s. Higher
bandwidth can help when a processor needs to move large amounts of data.

**Latency** is the time taken for a particular data request to begin
receiving a response.

A system can have high bandwidth but still experience delays from
latency.

## 7. Example: Loading a dataset in Python

Imagine you have a 5 GB CSV file.

1.  The file is stored on an SSD or HDD.
2.  Python reads the file.
3.  The operating system and Python allocate RAM for the data and
    intermediate objects.
4.  The CPU processes the data.
5.  Results may be written back to storage.

If the dataset and intermediate results need much more RAM than the
computer has, processing can become slow or fail.

## Quick review

1.  Why is RAM called volatile memory?
2.  What happens when a computer does not have enough RAM?
3.  What is the main difference between an SSD and an HDD?
4.  Does M.2 always mean NVMe?
5.  Explain bandwidth and latency in simple words.
6.  Why might a large dataset require more RAM than the file size?

------------------------------------------------------------------------

# Lesson 3 --- GPU, VRAM, and Parallel Computing

## 1. What is a GPU?

A **GPU (Graphics Processing Unit)** is a processor designed to perform
many operations in parallel.

GPUs were originally developed mainly for graphics. They are now widely
used in scientific computing, deep learning, simulation, and AI.

### CPU vs GPU

  -----------------------------------------------------------------------
  CPU                                 GPU
  ----------------------------------- -----------------------------------
  Designed for a wide variety of      Designed for high-throughput
  tasks                               parallel work

  Usually has fewer, more complex     Has many smaller processing units
  cores                               

  Strong at sequential and            Strong at large collections of
  control-heavy work                  similar operations

  Coordinates general computer work   Accelerates suitable parallel
                                      workloads
  -----------------------------------------------------------------------

A GPU does not replace a CPU. Most GPU-based systems use both.

## 2. What is parallel computing?

**Parallel computing** means splitting a large task into smaller
operations that can be performed at the same time.

Example: Imagine adding two arrays containing one million numbers.

-   A CPU can process groups of operations efficiently, depending on its
    cores and vector instructions.
-   A GPU can process many independent element-wise operations in
    parallel.

The actual speed depends on the workload, data movement, software, and
hardware.

## 3. Why is the GPU important for AI?

Deep-learning models perform many mathematical operations, especially:

-   Matrix multiplication
-   Vector operations
-   Convolutions
-   Attention operations

These operations can often be parallelized. GPUs are designed to execute
large numbers of such operations efficiently.

Examples of GPU workloads:

-   Training neural networks
-   Running large language models (LLMs)
-   Image generation
-   Computer vision
-   Scientific simulations

Not every AI task needs a powerful GPU. Small models and simple
data-processing tasks can run on a CPU.

## 4. VRAM --- GPU memory

**VRAM** is the memory available to a GPU. It stores data the GPU needs,
such as:

-   Model weights
-   Input batches
-   Intermediate activations
-   Gradients during training
-   Temporary computation data

For deep learning, VRAM capacity can determine whether a model and its
workload fit on one GPU.

### RAM vs VRAM

-   RAM is the main memory used by the CPU and the system.
-   VRAM is local memory used by the GPU.
-   They are not automatically interchangeable.
-   Moving data between system RAM and GPU memory takes time.

## 5. GPU memory capacity and model size

A model's weights require memory. For example, a model with 1 billion
parameters stored in 16-bit floating-point format needs approximately:

\[ 1,000,000,000 `\times 2`{=tex} `\text{ bytes}`{=tex}
`\approx 2`{=tex} `\text{ GB}`{=tex} \]

This is only the approximate memory for the weights. Real workloads also
need memory for activations, temporary buffers, gradients, and other
data.

During training, memory use can be much higher than the weight size
alone.

## 6. Precision formats

Numbers can be represented using different numerical formats.

Common examples:

-   **FP32:** 32-bit floating point; often used when higher numerical
    precision is useful.
-   **FP16:** 16-bit floating point; can reduce memory use and increase
    throughput on supported GPUs.
-   **BF16:** 16-bit format with a wider exponent range than FP16;
    commonly used in modern AI training.
-   **INT8 / lower-bit formats:** Quantized representations that can
    reduce memory use and accelerate supported inference workloads.

Lower precision is not automatically better. It must be supported by the
hardware and suitable for the model and task.

## 7. Training vs inference

**Training** is the process of adjusting model parameters using data. It
commonly involves forward computation, loss calculation, and
backpropagation.

**Inference** is using an already trained model to produce predictions
or responses.

Training often requires more computation and memory because the system
stores information needed to calculate gradients. Inference can be
lighter, although serving a large model to many users can still require
substantial GPU resources.

## Quick review

1.  What is a GPU designed to do?
2.  What is parallel computing?
3.  Why are GPUs useful for deep learning?
4.  What is VRAM used for?
5.  Why can a model fit in system RAM but not in GPU memory?
6.  What is the difference between training and inference?

------------------------------------------------------------------------

# Lesson 4 --- CUDA, GPU Programming, and Multi-GPU Systems

## 1. What is CUDA?

**CUDA (Compute Unified Device Architecture)** is NVIDIA's parallel
computing platform and programming model. It allows developers to use
supported NVIDIA GPUs for general-purpose computing, not only graphics.

CUDA includes tools and software components that help applications run
computations on NVIDIA GPUs.

Important distinction:

-   **GPU:** The physical processor.
-   **CUDA:** NVIDIA's platform and programming model for using
    supported GPUs.
-   **CUDA Toolkit:** A collection of development tools, libraries, and
    compiler components.
-   **CUDA cores:** NVIDIA GPU processing units. They are hardware
    components, not the CUDA software platform.

CUDA is specific to NVIDIA GPUs. Other GPU vendors have their own
software ecosystems.

## 2. How CPU and GPU work together

A simplified process:

1.  The CPU runs the main application.
2.  The application prepares input data.
3.  Data is transferred to GPU memory.
4.  The CPU launches a GPU computation, often called a kernel.
5.  The GPU executes many parallel operations.
6.  Results are returned to the CPU or used by another GPU operation.

Data transfer can become a bottleneck. A fast GPU does not guarantee a
fast program if it spends too much time waiting for data.

## 3. What is a CUDA kernel?

A **kernel** is a function that runs on the GPU. Many threads can
execute the same kernel on different data.

For example, a kernel could add two arrays element by element.

CUDA organizes threads into blocks and blocks into a grid. This
organization helps the GPU schedule parallel work.

You do not need to write CUDA C++ to use a GPU in every AI project.
Libraries such as PyTorch and TensorFlow can use GPU operations behind
the scenes.

## 4. CUDA libraries and AI frameworks

The CUDA ecosystem includes libraries that accelerate common operations.

Examples:

-   **cuBLAS:** Optimized linear algebra operations, including matrix
    multiplication.
-   **cuDNN:** GPU-accelerated deep-learning primitives.
-   **NCCL:** Communication operations between multiple GPUs.
-   **TensorRT:** NVIDIA software for optimizing and deploying AI
    inference.

AI frameworks:

-   **PyTorch**
-   **TensorFlow**
-   **JAX**

These frameworks can use GPU-accelerated libraries when the environment
is installed and configured correctly.

## 5. What is a GPU cluster?

A **GPU cluster** is a group of computers (nodes) connected through a
network, with GPUs available across those machines.

A cluster can contain:

-   Multiple server nodes
-   One or more GPUs per node
-   CPUs and system RAM
-   Local SSD storage
-   High-speed network adapters and switches
-   Power and cooling infrastructure

Clusters allow organizations to run workloads that are too large or too
time-consuming for one computer.

## 6. Multi-GPU computing

There are two common situations:

### Multiple GPUs in one server

Several GPUs are installed in one physical server. They may communicate
through PCIe or a high-speed GPU interconnect such as NVLink, depending
on the system.

### GPUs across multiple servers

GPUs in different servers communicate over a network. High-speed
networking is important because distributed training requires frequent
data exchange.

## 7. Distributed training concepts

-   **Data parallelism:** Each GPU has a copy of the model and processes
    a different part of the training data. Gradients are combined to
    update the model.
-   **Model parallelism:** Different parts of a model are placed on
    different GPUs.
-   **Pipeline parallelism:** Different model stages run on different
    devices, passing intermediate results between stages.
-   **Tensor parallelism:** Individual tensor operations are split
    across multiple GPUs.

The best method depends on model size, memory, network speed, and the
training workload.

## 8. GPU interconnects and networking

-   **PCIe:** A common high-speed connection for components such as GPUs
    and SSDs.
-   **NVLink:** NVIDIA's high-bandwidth GPU interconnect technology,
    supported by selected hardware.
-   **InfiniBand:** A high-performance networking technology often used
    in computing clusters.
-   **Ethernet:** A widely used networking technology, also available in
    high-performance data-center versions.

Fast communication matters because GPUs can spend time waiting for data
from other GPUs.

## 9. Scaling does not always mean linear speedup

If one GPU takes 10 hours, using four GPUs does not guarantee a 2.5-hour
run.

Reasons include:

-   Communication overhead
-   Work that cannot be parallelized
-   Data-loading bottlenecks
-   Uneven workload distribution
-   GPU memory limitations

Good distributed computing requires balancing computation,
communication, and data movement.

## Quick review

1.  What is CUDA?
2.  Is CUDA the same thing as a GPU?
3.  What is a CUDA kernel?
4.  What is the purpose of NCCL?
5.  What is a GPU cluster?
6.  Explain data parallelism and model parallelism.
7.  Why might four GPUs fail to provide four times the performance of
    one GPU?

------------------------------------------------------------------------

# Lesson 5 --- AI Data Centers and the Complete Infrastructure

## 1. What is a data center?

A **data center** is a facility that contains computing systems,
storage, networking, power, and cooling equipment.

Data centers support services such as:

-   Cloud computing
-   Websites and applications
-   Databases
-   Video streaming
-   AI model training
-   AI model inference

An AI data center is designed to support the high computing, memory,
networking, power, and cooling demands of AI workloads.

## 2. Main parts of an AI data center

### Compute servers

Servers provide CPUs, GPUs, RAM, and local storage. GPU servers are
designed to hold and power multiple GPUs.

### Storage systems

Storage keeps datasets, model checkpoints, logs, and application files.

Common storage types:

-   Local NVMe SSDs for fast access
-   Shared storage for data used by many servers
-   Object storage for large collections of files and datasets

### Networking

Networking connects servers, storage, and users.

A data center may use:

-   Network interface cards (NICs)
-   Switches and routers
-   Ethernet or InfiniBand
-   Fiber-optic links

### Power infrastructure

AI servers can consume significant electrical power. Data centers need
reliable power delivery, backup systems, and careful capacity planning.

Examples:

-   Utility power
-   Uninterruptible Power Supply (UPS)
-   Backup generators
-   Power distribution units (PDUs)

### Cooling infrastructure

GPUs and CPUs generate heat. Data centers must remove that heat to keep
equipment within safe operating temperatures.

Cooling methods include:

-   Air cooling
-   Direct-to-chip liquid cooling
-   Immersion cooling in specialized deployments

## 3. Why AI data centers need so much power and cooling

AI workloads can keep many GPUs operating at high utilization for long
periods.

This creates two connected requirements:

1.  Deliver enough electrical power to the servers.
2.  Remove the heat produced by the equipment.

Power and cooling capacity can limit how many servers a data center can
operate.

## 4. AI training infrastructure: an example workflow

Imagine a company training a large language model.

1.  **Dataset storage:** Training data is stored in a storage system.
2.  **Data loading:** CPU and data-processing workers read and prepare
    batches.
3.  **Data transfer:** Batches are sent to GPU memory.
4.  **GPU computation:** GPUs perform forward and backward computations.
5.  **GPU communication:** GPUs exchange information when distributed
    training requires it.
6.  **Checkpointing:** Model state is saved to storage so training can
    resume after interruption.
7.  **Evaluation:** The model is tested on evaluation data.
8.  **Deployment:** The trained model is made available for inference.

Each stage can become a bottleneck. A powerful GPU cluster still needs
fast storage, good networking, sufficient RAM, and reliable software.

## 5. AI inference infrastructure

After training, a model can be deployed to answer user requests.

A simplified inference workflow:

``` text
User Request
     |
Application / API
     |
Request Queue
     |
Inference Server
     |
CPU prepares input
     |
GPU runs model
     |
Response processing
     |
User receives response
```

An inference service may use several GPUs or servers to handle many
requests.

Important inference concepts:

-   **Latency:** How long one request takes.
-   **Throughput:** How many requests or tokens can be processed in a
    period of time.
-   **Batching:** Combining multiple requests to use hardware more
    efficiently.
-   **Quantization:** Using lower-bit numerical representations to
    reduce memory use and potentially improve speed.
-   **Serving:** Running a model so applications and users can access
    it.

## 6. Cloud GPU vs local GPU

  -----------------------------------------------------------------------
  Local GPU                           Cloud GPU
  ----------------------------------- -----------------------------------
  Hardware is physically available to Hardware is rented from a provider
  you                                 

  You manage the machine              Provider manages much of the
                                      infrastructure

  Upfront purchase cost               Usage-based or subscription cost

  Limited by your hardware            Can access larger systems when
                                      available

  Useful for learning and smaller     Useful for flexible or large
  workloads                           workloads
  -----------------------------------------------------------------------

Cloud GPUs are not automatically cheaper. Cost depends on usage time,
GPU type, storage, networking, and provider pricing.

## 7. Reliability and monitoring

Data centers need to detect problems before they cause major service
interruptions.

Common monitoring metrics:

-   GPU utilization
-   GPU memory usage
-   GPU temperature and power
-   CPU utilization
-   RAM usage
-   Disk capacity and read/write speed
-   Network throughput and errors
-   Server health

Other important concepts:

-   **Redundancy:** Having backup components or paths.
-   **Fault tolerance:** Continuing operation when some components fail.
-   **Checkpointing:** Saving progress so a workload can resume.
-   **Scheduling:** Assigning jobs to available compute resources.
-   **Orchestration:** Managing workloads across multiple machines.

## 8. Important AI infrastructure vocabulary

  -----------------------------------------------------------------------
  Term                                Simple meaning
  ----------------------------------- -----------------------------------
  Server                              A computer that provides resources
                                      or services

  Rack                                A frame that holds servers and
                                      networking equipment

  Node                                One computer in a cluster

  Cluster                             Multiple connected computers
                                      working together

  GPU utilization                     How busy a GPU is

  VRAM utilization                    How much GPU memory is in use

  Throughput                          Amount of work completed per unit
                                      of time

  Latency                             Time taken to complete a request

  Checkpoint                          A saved state of a model or
                                      training process

  Orchestration                       Coordinating workloads and
                                      resources

  Data parallelism                    Multiple devices process different
                                      data with model copies

  Inference serving                   Making a trained model available to
                                      applications
  -----------------------------------------------------------------------

## Quick review

1.  What is a data center?
2.  What makes an AI data center different from a basic office server
    room?
3.  Why are power and cooling important?
4.  Describe the path from a stored dataset to GPU computation.
5.  What is the difference between training and inference
    infrastructure?
6.  What is the difference between latency and throughput?
7.  Why are monitoring and checkpointing important?

------------------------------------------------------------------------

# Final Review --- Connect Everything Together

## 1. The complete computer-to-data-center picture

``` text
SOFTWARE
Operating System, Python, PyTorch, Applications
                     |
                     v
COMPUTER HARDWARE
CPU <----> RAM <----> SSD / HDD
 |
 | sends work and data
 v
GPU <----> VRAM
 |
 | CUDA and GPU libraries
 v
AI COMPUTATION
Training / Inference
 |
 | multiple GPUs and servers
 v
GPU CLUSTER
Nodes + Networking + Shared Storage
 |
 v
AI DATA CENTER
Compute + Storage + Network + Power + Cooling
```

## 2. Choose the right component for the job

  -----------------------------------------------------------------------
  Need                                Important hardware or technology
  ----------------------------------- -----------------------------------
  Run program instructions            CPU

  Keep active data available          RAM

  Store files permanently             SSD / HDD

  Perform parallel numerical          GPU
  operations                          

  Store data close to the GPU         VRAM

  Develop for supported NVIDIA GPUs   CUDA

  Coordinate multiple GPUs            GPU communication libraries and
                                      distributed software

  Connect multiple servers            High-speed networking

  Run large-scale AI workloads        GPU clusters and data centers

  Keep systems reliable               Power backup, cooling, monitoring,
                                      and redundancy
  -----------------------------------------------------------------------

## 3. Final self-test

Try to answer these without looking at the lessons:

1.  Explain what happens when you open a Python program and load a
    dataset.
2.  Why does a computer need both RAM and SSD storage?
3.  Explain CPU vs GPU using a practical example.
4.  What happens if a deep-learning model needs more VRAM than a GPU
    has?
5.  Explain CUDA, CUDA Toolkit, and CUDA cores. How are they different?
6.  What is the difference between a GPU server and a GPU cluster?
7.  Explain data parallelism in your own words.
8.  Why do distributed AI workloads need fast networking?
9.  Why do AI data centers require specialized power and cooling
    systems?
10. Describe the complete journey of an AI model: data storage,
    training, checkpointing, and inference.

## 4. Suggested practical activities

These activities help connect the theory to a real computer.

### Activity A --- Inspect your computer

On Windows:

-   Open Task Manager (`Ctrl + Shift + Esc`).
-   Select **Performance**.
-   Inspect CPU, Memory, Disk, and GPU.
-   Record the CPU model, number of logical processors, RAM capacity,
    disk type if available, and GPU model.

### Activity B --- Inspect hardware using Python

Install the optional library:

``` bash
pip install psutil
```

Run:

``` python
import psutil

print("CPU cores:", psutil.cpu_count(logical=False))
print("Logical CPUs:", psutil.cpu_count(logical=True))
print("RAM (GB):", round(psutil.virtual_memory().total / (1024**3), 2))
print("RAM used (%):", psutil.virtual_memory().percent)
```

This reports CPU counts and system RAM information. It does not identify
every hardware detail.

### Activity C --- Check GPU availability in PyTorch

If PyTorch is installed:

``` python
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())
```

`torch.cuda.is_available()` checks whether the installed PyTorch
environment can access a compatible CUDA GPU. A `False` result does not
necessarily mean the computer has no GPU; it may mean the GPU, driver,
or PyTorch installation is not configured for CUDA.

------------------------------------------------------------------------

## Key message

A computer is a system of cooperating components:

-   The **CPU** executes general instructions.
-   **RAM** holds active working data.
-   **SSD and HDD** store data long-term.
-   The **GPU** accelerates suitable parallel computations.
-   **VRAM** holds data needed by the GPU.
-   **CUDA** provides NVIDIA's platform for GPU computing.
-   **GPU clusters** connect multiple GPU-equipped computers.
-   **AI data centers** provide the compute, storage, networking, power,
    and cooling needed to operate AI at scale.

Understanding how data moves between these components is just as
important as understanding each component individually.
