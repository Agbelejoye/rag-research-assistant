# Papers that may be off topic (for review)

The arXiv keyword search let in some papers that mention agriculture only in passing. These are
**suggestions only**. Nothing has been removed. Mark each one Keep or Remove, then I can drop the
removed ones from `data/papers.jsonl`, rebuild the chunks and indexes, and update the counts.

Found by counting agriculture terms (crop, soil, farm, plant, yield and so on) in each title and
abstract, then reading the abstracts with the fewest. Papers with 5 or more terms were not reviewed.

## Likely off topic: agriculture is named only as one possible application

| Paper | Title | Why |
|---|---|---|
| 2412.06231 | A Scalable Decentralized Reinforcement Learning Framework for UAV Target Localization | UAV target localization; agriculture appears in a list of drone uses |
| 2504.11927 | Super-LoRa: Enhancing LoRa Throughput via Payload Superposition | Radio networking; agriculture is one example IoT use |
| 1808.05756 | Fast and Accurate, Convolutional Neural Network Based Approach for Object Detection from UAV | General UAV object detection; agriculture in a list of uses |
| 2111.03760 | Securing your Airspace: Detection of Drones Trespassing Protected Areas | Drone intrusion detection (e.g. nuclear plants) |
| 2304.00780 | Evaluating the Performance of Multi-Scan Integration for UAV LiDAR-based Tracking | Tracking drones with LiDAR; agriculture named as an industry |
| 2504.10555 | Beyond the Generative Learning Trilemma: Generative Model Assessment in Data Scarcity Domains | Generative models in general; medicine and agriculture as examples |
| 2012.08599 | Measurement Errors in Range-Based Localization Algorithms for UAVs | Radio localization; agriculture in a list of uses |
| 2211.09555 | UAV Assisted Data Collection for Internet of Things: A Survey | IoT data collection survey; agriculture in a list of uses |
| 2111.03443 | Nondestructive Testing of Composite Fibre Materials with Hyperspectral Imaging | Materials testing; agriculture only mentioned as another use of hyperspectral imaging |

## Mixed: partly relevant, your call

| Paper | Title | Why |
|---|---|---|
| 2109.01693 | Weakly Supervised Few-Shot Segmentation Via Meta-Learning | Evaluated on medical images (chest X-rays and others) and agricultural remote sensing; about half the content is medical |
| 2402.18618 | Urban Green Index estimation based on data collected by remote sensing for Romanian cities | Remote sensing of vegetation, but in cities rather than farms |
| 2311.13622 | TDiffDe: A Truncated Diffusion Model for Remote Sensing Hyperspectral Image Denoising | Remote sensing image processing; agriculture is the motivation, not the subject |
| 2501.10066 | A Comprehensive Insights into Drones: History, Classification, Architecture, Navigation, Applications | General drone survey with an agriculture section |
| 1506.06876 | Autonomous 3D Reconstruction Using a MAV | Drone 3D reconstruction with precision agriculture as the example application |
| 2411.15159 | Adaptive Sensor Placement Inspired by Bee Foraging | Environmental monitoring algorithm; precision agriculture is a target use |

## Low keyword count but on topic: suggest keeping

| Paper | Title | Why |
|---|---|---|
| 2211.06345 | A unified platform for GIS data management and analytics | Platform for estimating soil characteristics |
| 2402.15909 | Enhanced Droplet Analysis Using Generative Adversarial Networks | Droplet analysis for agricultural spraying devices |
| 2311.15206 | Insect-Foundation: A Foundation Model and Large-scale 1M Dataset for Visual Insect Understanding | Insect recognition for crop protection |
