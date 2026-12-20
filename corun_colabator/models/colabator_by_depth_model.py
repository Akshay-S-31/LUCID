import numpy as np
import random
import torch
from basicsr.data.degradations import random_add_gaussian_noise_pt, random_add_poisson_noise_pt
from basicsr.data.transforms import paired_random_crop
from .sr_model import SRModel
from basicsr.utils import DiffJPEG, USMSharp
from basicsr.utils.img_process_util import filter2D
from basicsr.utils.registry import MODEL_REGISTRY
from torch.nn import functional as F
from collections import OrderedDict
from basicsr.utils.dist_util import master_only
import os
import os.path as osp
from basicsr.utils import get_root_logger, tensor2img, imwrite
from basicsr.metrics import calculate_metric
import pyiqa
import time
from tqdm import tqdm
import corun_colabator.archs.open_clip as open_clip
import corun_colabator.archs.memory_bank as memory_bank
from corun_colabator.archs.corun_arch import enable_mc_dropout, disable_mc_dropout
from corun_colabator.archs.quadtree_router import QuadtreeRouter, joint_uncertainty
from corun_colabator.archs.aleatoric_head import AleatoricHead, beta_nll_loss
from corun_colabator.utils.airlight import estimate_airlight


def airlight_term(transmission, airlight=None):
    """Scattered light A*(1 - T) of the ASM. None means A = 1 (LUCID v1)."""
    if airlight is None:
        return 1 - transmission
    return airlight * (1 - transmission)


class Mixing_Augment:
    def __init__(self, mixup_beta, use_identity, device):
        self.dist = torch.distributions.beta.Beta(torch.tensor([mixup_beta]), torch.tensor([mixup_beta]))
        self.device = device

        self.use_identity = use_identity

        self.augments = [self.mixup]

    def mixup(self, target, input_):
        lam = self.dist.rsample((1, 1)).item()

        r_index = torch.randperm(target.size(0)).to(self.device)

        target = lam * target + (1 - lam) * target[r_index, :]
        input_ = lam * input_ + (1 - lam) * input_[r_index, :]

        return target, input_

    def __call__(self, target, input_):
        if self.use_identity:
            augment = random.randint(0, len(self.augments))
            if augment < len(self.augments):
                target, input_ = self.augments[augment](target, input_)
        else:
            augment = random.randint(0, len(self.augments) - 1)
            target, input_ = self.augments[augment](target, input_)
        return target, input_


@MODEL_REGISTRY.register()
class Colabator_by_Depth(SRModel):
    """
    It is trained without GAN losses.
    It mainly performs:
    1. randomly synthesize LQ images in GPU tensors
    2. optimize the networks with GAN training.
    """

    def __init__(self, opt):
        super(Colabator_by_Depth, self).__init__(opt)
        if self.is_train:
            self.mixing_flag = self.opt['train']['mixing_augs'].get('mixup', False)
            if self.mixing_flag:
                mixup_beta = self.opt['train']['mixing_augs'].get('mixup_beta', 1.2)
                use_identity = self.opt['train']['mixing_augs'].get('use_identity', False)
                self.mixing_augmentation = Mixing_Augment(mixup_beta, use_identity, self.device)

        if self.is_train:
            self.block_size = self.opt['colabator'].get('block_size', None)
            if self.opt['colabator'].get('use_clip', False) or self.opt['train'].get('use_clip_loss', False):
                self.init_clip()
            if self.opt['colabator'].get('use_nr_iqa', False):
                self.init_nriqa()
            self.init_mmb()
            self.init_lucid()

    def init_lucid(self):
        """Set up the LUCID additions: MC-Dropout sampling and the quadtree router.

        Every knob is read from the `colabator` option block so the values in the
        paper are visible in the config rather than buried in the code.
        """
        cfg = self.opt['colabator']
        # Teacher-only MC Dropout (paper Sec. "Teacher-only MC Dropout").
        self.mc_K = int(cfg.get('mc_K', 5))
        # ASM gate threshold tau_ASM (paper Eq. 5).
        self.tau_asm = float(cfg.get('uncertainty_threshold', 0.05))
        # Joint quadtree spatial routing (paper Sec. "Joint Quadtree Spatial Routing").
        self.use_quadtree = bool(cfg.get('use_quadtree', True))
        self.quadtree_router = None
        if self.use_quadtree:
            self.quadtree_router = QuadtreeRouter(
                scorer=self.score_blocks,
                sizes=cfg.get('quadtree_sizes', [64, 32, 16, 8]),
                tau_q=float(cfg.get('tau_q', 0.12)),
                tau_crit=float(cfg.get('tau_crit', 0.22)),
                max_batch=int(cfg.get('scorer_batch', 64)),
            )

        # LUCID v2 switches. Every default reproduces v1.
        self.use_airlight_est = bool(cfg.get('use_airlight_est', False))
        self.use_aleatoric = bool(cfg.get('use_aleatoric', False))
        self.ale_warmup = int(cfg.get('ale_warmup_iters', 1000))
        self.ale_percentile = float(cfg.get('ale_percentile', 0.90))
        self._ale_samples = []
        if self.use_aleatoric and self.quadtree_router is None:
            raise ValueError('use_aleatoric needs use_quadtree: true')

    def setup_optimizers(self):
        super(Colabator_by_Depth, self).setup_optimizers()
        # The aleatoric head has its own optimizer: it is trained on synthetic
        # pairs and shares no parameter or gradient with the generator.
        if self.opt['colabator'].get('use_aleatoric', False):
            self.net_ale = AleatoricHead().to(self.device)
            self.optimizer_ale = torch.optim.Adam(
                self.net_ale.parameters(), lr=float(self.opt['colabator'].get('ale_lr', 1e-4)))
            self.optimizers.append(self.optimizer_ale)

    def save(self, epoch, current_iter):
        if getattr(self, 'net_ale', None) is not None:
            self.save_network(self.net_ale, 'net_ale', current_iter)
        super(Colabator_by_Depth, self).save(epoch, current_iter)

    def resume_training(self, resume_state):
        super(Colabator_by_Depth, self).resume_training(resume_state)
        models_dir, it = self.opt['path']['models'], resume_state['iter']
        if getattr(self, 'net_ale', None) is not None:
            self.load_network(self.net_ale, osp.join(models_dir, f'net_ale_{it}.pth'), True, 'params')
        # v1 starts an empty label pool on resume; the v2 configs restore it.
        if self.opt['colabator'].get('resume_memory_bank', False):
            self.memory_bank.load(osp.join(models_dir, 'memory_bank', str(it), 'memory_bank.pkl'))

    @torch.no_grad()
    def aleatoric_variance(self, real, scene, transmission, current_iter):
        """sigma^2_ale of the teacher prediction, and the discard threshold.

        tau_ale is one number for the whole run: the `ale_percentile` quantile
        of 8x8 block means over the real images seen in the second half of the
        warm-up. Until it is set, nothing is discarded.
        """
        var = self.net_ale(real, scene, transmission).exp()
        if torch.isnan(self.net_ale.tau_ale):
            if current_iter > self.ale_warmup // 2:
                self._ale_samples.append(F.avg_pool2d(var, 8).flatten().cpu())
            enough = len(self._ale_samples) >= max(1, min(100, self.ale_warmup // 4))
            if current_iter >= self.ale_warmup and enough:
                tau = torch.quantile(torch.cat(self._ale_samples), self.ale_percentile)
                self.net_ale.tau_ale.fill_(tau.item())
                self._ale_samples = []
                get_root_logger().info(f'tau_ale set to {tau.item():.4e} at iter {current_iter}')
        tau = self.net_ale.tau_ale.item()
        return var, (None if np.isnan(tau) else tau)

    def score_blocks(self, blocks):
        """Combined DA-CLIP + MUSIQ reliability weight for a batch of crops.

        Mirrors the arithmetic that `labal_selection` applies to its uniform
        grid, so the router's per-leaf weight is directly comparable to the flat
        mask it replaces:

            M_leaf = (nr_iqa_term + clip_term) / (len(degradation_type) + 1)

        Args:
            blocks (Tensor): [N, 3, h, w] crops in [0, 1].

        Returns:
            Tensor: [N] weights, later clamped to [0, 1] by the router.
        """
        with torch.no_grad():
            if self.opt['colabator'].get('use_nr_iqa', False):
                nr = self.nr_iqa(blocks).reshape(-1)
                nr = (nr - self.nr_iqa_scale[0]) / (self.nr_iqa_scale[1] - self.nr_iqa_scale[0])
                if self.nr_iqa_better != 'higher':
                    nr = 1 - nr
            else:
                nr = torch.zeros(blocks.shape[0], device=blocks.device)

            if self.opt['colabator'].get('use_clip', False):
                n_degr = len(self.degradation_type)
                clip_term = n_degr - self.get_clip_degrad_rate(blocks).reshape(-1)
                if self.clip_better != 'higher':
                    clip_term = n_degr - clip_term
            else:
                n_degr = len(self.degradation_type) if self.degradation_type else 0
                clip_term = torch.zeros(blocks.shape[0], device=blocks.device)

            return (nr + clip_term) / (n_degr + 1)

    @torch.no_grad()
    def mc_teacher_forward(self, real):
        """Draw K stochastic teacher samples (paper Eq. 6-7).

        Dropout is enabled only on the teacher's dropout layers; every other
        layer stays in eval(). The student is never sampled this way, so the
        deployed generator is deterministic and inference cost is unchanged.

        Returns:
            tuple: (J_mu, T_mu, var_J, var_T). With mc_K <= 1 the variances are
            zero and the means reduce to a single deterministic pass.
        """
        net = self.net_g_ema
        if self.mc_K <= 1:
            pl, pt = net(real, finetune=True)
            j = pl[0].clamp(0, 1)
            t = pt[0]
            return j, t, torch.zeros_like(j), torch.zeros_like(t)

        enable_mc_dropout(net)
        try:
            js, ts = [], []
            for _ in range(self.mc_K):
                pl, pt = net(real, finetune=True)
                js.append(pl[0].clamp(0, 1))
                ts.append(pt[0])
        finally:
            # Always restore determinism, even if a forward pass raises.
            disable_mc_dropout(net)

        j_stack = torch.stack(js, dim=0)
        t_stack = torch.stack(ts, dim=0)
        return (j_stack.mean(0), t_stack.mean(0),
                j_stack.var(0, unbiased=False), t_stack.var(0, unbiased=False))

    def init_clip(self):
        clip_model_type = self.opt['colabator'].get('clip_model_type', None)
        checkpoint = self.opt['colabator'].get('pretrained_clip_weight', None)
        tokenizer_type = self.opt['colabator'].get('tokenizer_type', None)
        self.clip_better = self.opt['colabator'].get('clip_better', None)
        self.degradation_type = self.opt['colabator'].get('degradation_type', None)
        self.weight_map_calculation = self.opt['colabator'].get('weight_map_calculation', 'addition')

        self.clip_model, self.clip_preprocess = open_clip.create_model_from_pretrained(clip_model_type,                                                               pretrained=checkpoint)
        self.clip_model = self.model_to_device(self.clip_model)
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer(tokenizer_type)
        degradations = ['motion-blurry', 'hazy', 'jpeg-compressed', 'low-light', 'noisy', 'raindrop', 'rainy',
                        'shadowed', 'snowy', 'uncompleted']
        text = self.tokenizer(degradations)
        text = text.to(self.device)

        with torch.no_grad(), torch.cuda.amp.autocast():
            if self.opt['dist']:
                text_features = self.clip_model.module.encode_text(text)
            else:
                text_features = self.clip_model.encode_text(text)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            self.text_features = text_features

    def init_nriqa(self):
        nr_iqa_type = self.opt['colabator'].get('nr_iqa_type', None)
        self.nr_iqa_better = self.opt['colabator'].get('nr_iqa_better', None)
        self.nr_iqa_scale = self.opt['colabator'].get('nr_iqa_scale', None)
        self.nr_iqa = pyiqa.create_metric(nr_iqa_type)
        self.nr_iqa = self.model_to_device(self.nr_iqa).eval()

    def init_mmb(self):
        self.memory_bank = memory_bank.Memory_bank(
            mode=self.opt['colabator'].get('memory_bank_mode', 'colabator')).to('cpu')
        memory_bank_path = self.opt['path'].get('pretrain_network_memory_bank', None)
        if memory_bank_path is not None:
            self.memory_bank.load_state_dict(torch.load(memory_bank_path))

    def block_image(self, image, block_size):
        B, C, H, W = image.size()
        BH, BW = block_size

        # Calculate the image shape after the block
        num_H = H // BH
        num_W = W // BW

        # Reshape the image into a block shape
        blocked_image = image.view(B, C, num_H, BH, num_W, BW)

        # Exchange dimensions so that the blocks are in the right place.
        blocked_image = blocked_image.permute(2, 4, 0, 1, 3, 5).contiguous()

        # Reshaped to the original shape
        blocked_image = blocked_image.view(num_H * num_W * B, C, BH, BW)

        return blocked_image

    def unblock_image(self, blocked_image, block_size, original_shape):
        B, C, H, W = original_shape
        BH, BW = block_size

        # Calculate the image shape after the block
        num_H = H // BH
        num_W = W // BW

        # Reshape the image into a block shape
        blocked_image = blocked_image.view(num_H, num_W, B, 1, 1)

        # Exchange dimensions so that the blocks are in the right place.
        blocked_image = blocked_image.permute(2, 0, 3, 1, 4).contiguous()

        # Reshaped to the original shape
        blocked_image = blocked_image.view(B, 1, num_H, num_W)

        # Resize to original shape
        blocked_image = torch.nn.functional.interpolate(blocked_image, (H, W), mode='bilinear', align_corners=False)

        return blocked_image

    def get_clip_degrad_rate(self, img):
        image = self.clip_preprocess(img)
        sum_probs = 0
        for degradation in self.degradation_type:
            with torch.no_grad(), torch.cuda.amp.autocast():
                if self.opt['dist']:
                    _, degra_features = self.clip_model.module.encode_image(image, control=True)
                else:
                    _, degra_features = self.clip_model.encode_image(image, control=True)
                # image_features /= image_features.norm(dim=-1, keepdim=True)
                degra_features /= degra_features.norm(dim=-1, keepdim=True)
                text_probs = (100.0 * degra_features @ self.text_features.T).softmax(dim=-1)
                probs = text_probs[:, degradation]
                sum_probs = sum_probs + probs
        return sum_probs

    def get_batch_avg_degrad_rate(self, imgs):
        sum_rate = self.get_clip_degrad_rate(imgs)
        sum_rate = sum_rate.mean()
        return sum_rate / imgs.shape[0]


    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)
        if 'real' in data:
            self.real = data['real'].to(self.device)
        if 't' in data:
            self.transmission = data['t'].to(self.device)
        if 'A' in data:
            self.airlight = data['A'].to(self.device)
        if 'real_strong' in data:
            self.real_strong = data['real_strong'].to(self.device)
        if 'real_name' in data:
            self.real_name = data['real_name']
        if 'mini_gt_size' in data:
            self.mini_gt_size = data['mini_gt_size']
        if 'gt_size' in data:
            self.gt_size = data['gt_size']

        if self.is_train and self.mixing_flag:
            self.gt, self.lq = self.mixing_augmentation(self.gt, self.lq)

    def test(self):
        window_size = self.opt['val'].get('window_size', 0)
        if window_size:
            lq, mod_pad_h, mod_pad_w = self.pad_test(self.lq,window_size)
        else:
            lq = self.lq

        # if hasattr(self, 'net_g_ema'):
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.outputs, self.output_transmissions, self.step_images, self.recon_images = self.net_g_ema(
                    img=lq, debug=True)
                self.output = self.outputs[0].clamp(0,1)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.outputs, self.output_transmissions, self.step_images, self.recon_images = self.net_g(
                    img=lq, debug=True)
                self.output = self.outputs[0].clamp(0,1)
            self.net_g.train()


        if window_size:
            scale = self.opt.get('scale', 1)
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - mod_pad_h * scale, 0:w - mod_pad_w * scale]

    def labal_selection(self, teacher_transmission, teacher, joint_uncertainty_map=None, phys_error=None, aleatoric=None, tau_ale=None): # teacher is pseudo label
        teacher_tar = teacher.detach()
        original_shape = teacher_tar.size()
        with torch.no_grad():
            # block image
            teacher_tar_blocks = self.block_image(teacher_tar, (self.block_size, self.block_size))
            if self.opt['colabator'].get('use_nr_iqa', False):
                # local
                teacher_nr_iqa_score_sequence = self.nr_iqa(teacher_tar_blocks)
                # global
                teacher_nr_iqa_score = (self.nr_iqa(teacher_tar) - self.nr_iqa_scale[0]) / (
                            self.nr_iqa_scale[1] - self.nr_iqa_scale[0])
                # unblock image
                if self.nr_iqa_scale != 'sigmoid':
                    teacher_nr_iqa_score_mask = (self.unblock_image(teacher_nr_iqa_score_sequence,
                                                                    (self.block_size, self.block_size),
                                                                    original_shape) - self.nr_iqa_scale[0]) / (
                                                            self.nr_iqa_scale[1] - self.nr_iqa_scale[0])
                else:
                    teacher_nr_iqa_score_mask = torch.sigmoid(self.unblock_image(teacher_nr_iqa_score_sequence,
                                                                                 (self.block_size, self.block_size),
                                                                                 original_shape))
                if self.nr_iqa_better == 'higher': # if higher is better, then the score is higher, the mask is 1
                    teacher_nr_iqa_score_mask = teacher_nr_iqa_score_mask
                    teacher_nr_iqa_score = teacher_nr_iqa_score
                else: # if lower is better, then the score is lower, the mask is 1
                    teacher_nr_iqa_score_mask = 1 - teacher_nr_iqa_score_mask
                    teacher_nr_iqa_score = 1 - teacher_nr_iqa_score
            else:
                teacher_nr_iqa_score_mask = 0
                teacher_nr_iqa_score = 0

            if self.opt['colabator'].get('use_clip', False):
                # local
                teacher_score_sequence = self.get_clip_degrad_rate(teacher_tar_blocks)
                # global
                teacher_score = self.get_clip_degrad_rate(teacher_tar)
                # unblock image
                teacher_score_mask = len(self.degradation_type) - self.unblock_image(teacher_score_sequence,
                                                                                     (self.block_size, self.block_size),
                                                                                     original_shape)
                if self.clip_better == 'higher':
                    teacher_score = teacher_score
                    teacher_score_mask = teacher_score_mask
                else:
                    teacher_score = len(self.degradation_type) - teacher_score
                    teacher_score_mask = len(self.degradation_type) - teacher_score_mask
            else:
                teacher_score_mask = 0
                teacher_score = 0

        if joint_uncertainty_map is not None and self.quadtree_router is not None:
            # Joint quadtree spatial routing. The router scores each leaf with
            # the same DA-CLIP + MUSIQ evaluator used above, producing the
            # multi-scale reliability mask.
            teacher_mask = self.quadtree_router(teacher_tar, joint_uncertainty_map, aleatoric, tau_ale)

            # Physical ASM gate (paper Eq. 5). The paper specifies both
            # mechanisms: the gate accepts a block only when its reconstruction
            # error falls below tau_ASM, and the router separately fuses
            # eps_phys with the teacher variances into U_joint. The gate is
            # applied on the raw drift error, since tau_ASM is defined as an MSE
            # on the [0,1] image range -- U_joint is min-max normalised and is
            # not on that scale.
            if phys_error is not None:
                err_blocks = self.block_image(phys_error, (self.block_size, self.block_size))
                block_err = err_blocks.mean(dim=(1, 2, 3))
                confidence_gate = (block_err < self.tau_asm).float()
                confidence_gate_mask = self.unblock_image(
                    confidence_gate, (self.block_size, self.block_size), original_shape)
                teacher_mask = teacher_mask * confidence_gate_mask

            # Retention is the fraction of the image still able to contribute
            # gradient after both the router and the gate have been applied.
            self._data_retention_rate = (teacher_mask > 0).float().mean().item()

            # Set LUCID_DEBUG_ROUTER=1 to print what the router actually saw.
            # data_retention alone cannot distinguish "nothing exceeded
            # tau_crit" from "U_joint is flat" from "the variances are zero",
            # and those need different fixes.
            if os.environ.get('LUCID_DEBUG_ROUTER'):
                u = joint_uncertainty_map
                r = self.quadtree_router
                print(f'[router] mc_K={self.mc_K} tau_q={r.tau_q} '
                      f'tau_crit={r.tau_crit} sizes={r.sizes}\n'
                      f'[router] U_joint  min={u.min().item():.4f} '
                      f'mean={u.mean().item():.4f} max={u.max().item():.4f}\n'
                      f'[router] mask     min={teacher_mask.min().item():.4f} '
                      f'mean={teacher_mask.mean().item():.4f} '
                      f'max={teacher_mask.max().item():.4f} '
                      f'zeros={(teacher_mask == 0).float().mean().item():.4f}\n'
                      f'[router] retention={self._data_retention_rate:.4f}',
                      flush=True)

        elif joint_uncertainty_map is not None:
            # Fallback: flat ASM gate on the uniform block grid, used when
            # colabator.use_quadtree is false.
            uncertainty_blocks = self.block_image(joint_uncertainty_map, (self.block_size, self.block_size))
            block_uncertainties = uncertainty_blocks.mean(dim=(1, 2, 3))
            confidence_gate = (block_uncertainties < self.tau_asm).float()
            confidence_gate_mask = self.unblock_image(confidence_gate, (self.block_size, self.block_size), original_shape)

            if self.weight_map_calculation == 'multiplication':
                teacher_mask = teacher_nr_iqa_score_mask * (teacher_score_mask / len(self.degradation_type)) * confidence_gate_mask
            else:
                teacher_mask = ((teacher_nr_iqa_score_mask + teacher_score_mask) / (len(self.degradation_type) + 1)) * confidence_gate_mask
            self._data_retention_rate = confidence_gate.mean().item()
            if os.environ.get('LUCID_DEBUG_ROUTER'):
                print('[router] FLAT-GATE branch taken (quadtree disabled)', flush=True)

        else:
            # No uncertainty signal at all: stock Colabator weighting.
            if self.weight_map_calculation == 'multiplication':
                teacher_mask = teacher_nr_iqa_score_mask * (teacher_score_mask / len(self.degradation_type))
            else:
                teacher_mask = (teacher_nr_iqa_score_mask + teacher_score_mask) / (len(self.degradation_type) + 1)
            self._data_retention_rate = 1.0
            if os.environ.get('LUCID_DEBUG_ROUTER'):
                print('[router] NO-UNCERTAINTY branch taken -- retention forced to 1.0',
                      flush=True)

        teacher, teacher_transmission, teacher_nr_iqa_score, teacher_score, teacher_mask = self.memory_bank(self.real_name, teacher, teacher_transmission, teacher_nr_iqa_score, teacher_score, self.device, teacher_mask)
        teacher = teacher.to(self.device)
        teacher_transmission = teacher_transmission.to(self.device)

        return teacher_transmission, teacher, teacher_mask



    def optimize_parameters(self, current_iter, log_vars=None):
        if current_iter % self.opt['logger']['save_checkpoint_freq'] == 0:
            self.save_memory_bank(current_iter)

        self.optimizer_g.zero_grad()
        outputs, transmissions = self.net_g(self.lq, finetune=True)
        output = outputs[0].clamp(0, 1)
        transmission = transmissions[0]
        # E1: the true airlight for synthetic images, an estimate for real ones.
        # The strongly augmented image gets its own, as colour jitter moves A.
        a_syn = a_real = a_strong = None
        if self.use_airlight_est:
            a_syn = self.airlight
            a_real = estimate_airlight(self.real)
            a_strong = estimate_airlight(self.real_strong)
        recon_lq = output * transmission + airlight_term(transmission, a_syn)

        # Teacher-only MC Dropout: K stochastic passes give the means that feed
        # the ASM reconstruction and the variances that feed the router
        # (paper Eq. 6-7).
        pseudo_label, pseudo_transmission, var_j, var_t = self.mc_teacher_forward(self.real)

        # Physical drift error (paper Eq. 4-5): how well the teacher's own
        # prediction re-explains the observed hazy image under the ASM.
        I_recon = pseudo_label * pseudo_transmission + airlight_term(pseudo_transmission, a_real)
        phys_error = torch.mean((I_recon - self.real) ** 2, dim=1, keepdim=True)

        # Joint uncertainty map (paper Eq. 8). With the quadtree enabled this
        # fuses epistemic variance with physical inconsistency; with it disabled
        # the flat ASM gate thresholds the raw drift error directly, so the two
        # paths stay on their own natural scales.
        if self.use_quadtree:
            joint_uncertainty_map = joint_uncertainty(var_j, var_t, phys_error)
        else:
            joint_uncertainty_map = phys_error

        var_ale = tau_ale = None
        if self.use_aleatoric:
            var_ale, tau_ale = self.aleatoric_variance(self.real, pseudo_label, pseudo_transmission, current_iter)

        real_outputs, real_transmissions = self.net_g(self.real_strong, finetune=True)
        real_output = real_outputs[0]
        real_transmission = real_transmissions[0]
        pseudo_transmission, pseudo_label, pseudo_mask = self.labal_selection(
            pseudo_transmission, pseudo_label, joint_uncertainty_map, phys_error, var_ale, tau_ale)
        recon_real_lq = real_output * real_transmission + airlight_term(real_transmission, a_strong)

        ###########################################
        # this is a sample
        # you can modify this part for your losses

        l_total = 0
        loss_dict = OrderedDict()

        if self.cri_pix:
            l_pix = self.cri_pix(output, self.gt).mean()
            if pseudo_label is not None:
                l_pix += (self.cri_pix(real_output, pseudo_label) * pseudo_mask * 2).mean()
            loss_dict['l_pix'] = l_pix
            l_pix = l_pix * 5
            l_total += l_pix

            l_asm = (self.cri_pix(recon_real_lq, self.real_strong) * pseudo_mask).mean() * 0.01
            loss_dict['l_asm'] = l_asm
            l_total += l_asm

        if self.opt['train'].get('use_clip_loss', False):
            # L_Dens (paper Eq. for L_fine). The synthetic term is unmasked
            # because it operates on data with valid ground truth. The real term
            # is scaled by M_bar, the scalar mean of the reliability mask, so a
            # pseudo-label the router rejected contributes no density signal
            # either -- previously this term was applied unconditionally, which
            # was the one pathway through which a rejected label could still
            # reach the student.
            clip_loss = self.get_batch_avg_degrad_rate(output)
            clip_loss = clip_loss + self.get_batch_avg_degrad_rate(real_output) * pseudo_mask.mean()
            loss_dict['clip_loss'] = clip_loss
            l_total += clip_loss

        # perceptual loss
        if self.cri_contrastperceptual:
            l_percep, l_style = self.cri_contrastperceptual.standard_perceptual_loss(output, self.gt)
            l_contrast_percep, l_contrast_style = self.cri_contrastperceptual(real_output, pseudo_label, self.real_strong)
            if l_percep is not None:
                l_total += (l_percep * 0.2)
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += (l_style * 0.2)
                loss_dict['l_style'] = l_style
            if l_contrast_percep is not None:
                l_total += l_contrast_percep * pseudo_mask.mean()
                loss_dict['l_contrast_percep'] = l_contrast_percep * pseudo_mask.mean()
            if l_contrast_style is not None:
                l_total += l_contrast_style * pseudo_mask.mean()
                loss_dict['l_contrast_style'] = l_contrast_style * pseudo_mask.mean()

        ###########################################

        l_total.backward()
        # Optional clipping (off in v1). A non-finite gradient skips the step
        # instead of destroying the run.
        clip_norm = self.opt['train'].get('grad_clip_norm', None)
        if clip_norm:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), float(clip_norm))
            loss_dict['grad_norm'] = grad_norm
            if torch.isfinite(grad_norm):
                self.optimizer_g.step()
            else:
                self.skipped_steps = getattr(self, 'skipped_steps', 0) + 1
                self.optimizer_g.zero_grad()
            loss_dict['skipped_steps'] = torch.tensor(float(getattr(self, 'skipped_steps', 0)))
        else:
            self.optimizer_g.step()

        if self.use_aleatoric:
            # Synthetic pairs only. J and T are detached, so the generator gets
            # no gradient from this loss.
            self.optimizer_ale.zero_grad()
            log_var = self.net_ale(self.lq, output, transmission)
            sq_err = ((self.gt - output.detach()) ** 2).mean(dim=1, keepdim=True)
            l_ale = beta_nll_loss(log_var, sq_err)
            l_ale.backward()
            self.optimizer_ale.step()
            loss_dict['l_ale'] = l_ale.detach()
            loss_dict['ale_log_var'] = log_var.detach().mean()
            if tau_ale is not None:
                loss_dict['ale_discard'] = (F.avg_pool2d(var_ale, 8) > tau_ale).float().mean()
        if self.use_airlight_est:
            loss_dict['airlight_real'] = a_real.mean()
            loss_dict['airlight_syn_err'] = (estimate_airlight(self.lq) - self.airlight).abs().mean()
        if self.memory_bank.replaced_frac is not None:
            loss_dict['pool_replaced'] = torch.tensor(self.memory_bank.replaced_frac)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

        # Log data retention from the router.
        #
        # The per-iteration value is genuinely noisy: it is the retained
        # fraction of a single real image, and across URHI that ranges from
        # under 0.05 to 1.0. With print_freq at 500 the log would otherwise
        # show one arbitrary sample, which is unreadable as a trend and was
        # initially mistaken for the gate never firing. The cumulative mean is
        # the figure an ablation should compare.
        if hasattr(self, '_data_retention_rate'):
            self._retention_sum = getattr(self, '_retention_sum', 0.0) + self._data_retention_rate
            self._retention_count = getattr(self, '_retention_count', 0) + 1
            loss_dict['data_retention'] = torch.tensor(self._data_retention_rate)
            loss_dict['data_retention_avg'] = torch.tensor(
                self._retention_sum / self._retention_count)

        self.log_dict = self.reduce_loss_dict(loss_dict)
